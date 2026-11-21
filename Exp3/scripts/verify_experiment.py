"""Independent numerical checks and lossless packing of locally trained codebooks."""
import ast
import json
from collections import namedtuple
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
Codebook = namedtuple('Codebook', ['centroids', 'labels'])


def load_definitions():
    """Import definitions without executing downloads, training or evaluations."""
    source = ast.parse((ROOT / 'lab3.py').read_text(encoding='utf-8'))
    imports = [n for n in source.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    definitions = [n for n in source.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    ns = {'Codebook': Codebook}
    exec(compile(ast.Module(body=imports, type_ignores=[]), 'lab3.py', 'exec'), ns)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), 'lab3.py', 'exec'), ns)
    return ns


def pack_labels(labels, bits):
    values = labels.cpu().numpy().astype(np.uint8)
    per_byte = 8 // bits
    values = np.pad(values, (0, (-len(values)) % per_byte))
    packed = np.zeros(len(values) // per_byte, dtype=np.uint8)
    for i in range(per_byte):
        packed |= values[i::per_byte] << (i * bits)
    return torch.from_numpy(packed)


def unpack_labels(packed, bits, count):
    per_byte = 8 // bits
    packed = packed.numpy()
    values = np.empty(len(packed) * per_byte, dtype=np.int64)
    for i in range(per_byte):
        values[i::per_byte] = (packed >> (i * bits)) & ((1 << bits) - 1)
    return torch.from_numpy(values[:count])


def verify():
    torch.manual_seed(123)
    torch.set_num_threads(4)
    ns = load_definitions()
    checks = []

    def passed(name):
        checks.append(name)
        print('PASS', name, flush=True)

    # Q4: narrow only after saturation. Original scaffold can wrap here.
    x = torch.tensor([-1000., -128., 0., 127., 1000.])
    assert ns['linear_quantize'](x, 8, 1., 0).tolist() == [-128, -128, 0, 127, 127]
    passed('saturating int8 conversion')
    assert ns['linear_quantize'](torch.tensor([-1e20, 1e20]), 32, 1., 0, torch.int32).tolist() == [-2147483648, 2147483647]
    passed('saturating int32 bias conversion')
    for x in [torch.zeros(5), torch.full((5,), 2.), torch.full((5,), -2.)]:
        scale, zero = ns['get_quantization_scale_and_zero_point'](x, 8)
        q = ns['linear_quantize'](x, 8, scale, zero)
        assert scale > 0 and torch.isfinite(q.float()).all()
        assert (scale * (q.float() - zero) - x).abs().max() <= scale
    passed('constant and one-sided activation ranges')

    # Q3: nonempty clusters must take their arithmetic mean; empty stays finite.
    cb = Codebook(torch.tensor([0., 1., 9.]), torch.tensor([0, 0, 1, 1]))
    ns['update_codebook'](torch.tensor([1., 3., 5., 7.]), cb)
    assert cb.centroids.tolist() == [2., 6., 9.]
    passed('centroid means and empty-cluster preservation')
    values = torch.randn(2048)
    cb = ns['k_means_quantize'](values, 4)
    assert torch.equal(values, cb.centroids[cb.labels])
    assert values.unique().numel() <= 16
    passed('large-tensor k-means decode and bitwidth bound')

    # Q7: compare with explicit centering (bias-shift algebra), including None.
    x = torch.randint(-5, 6, (3, 8), dtype=torch.int8)
    w = torch.randint(-5, 6, (4, 8), dtype=torch.int8)
    bias = torch.randint(-10, 10, (4,), dtype=torch.int32)
    z, out_z, sx, sw, sy = -3, 2, 0.1, torch.full((4, 1), 0.2), 0.2
    shifted = ns['shift_quantized_linear_bias'](bias, w, z)
    out = ns['quantized_linear'](x, w, shifted, 8, 8, z, out_z, sx, sw, sy)
    ref = torch.nn.functional.linear(x.int() - z, w.int(), bias).float() * (sx * sw / sy).view(1, -1) + out_z
    assert torch.equal(out, ref.round().clamp(-128, 127).to(torch.int8))
    passed('CPU linear bias-shift algebra')
    gpu = ns['quantized_linear'](x.cuda(), w.cuda(), shifted.cuda(), 8, 8, z, out_z, sx, sw.cuda(), sy)
    assert torch.equal(out, gpu.cpu())
    ns['quantized_linear'](x.cuda(), w.cuda(), None, 8, 8, 0, out_z, sx, sw.cuda(), sy)
    passed('GPU linear reference and optional bias')

    # Q8: zero-point padding, groups, dilation, CPU integer MAC vs explicit reference.
    for groups, dilation in [(1, 1), (2, 1)]:
        x = torch.randint(-5, 6, (2, 4, 7, 7), dtype=torch.int8)
        w = torch.randint(-5, 6, (4, 4 // groups, 3, 3), dtype=torch.int8)
        bias = torch.randint(-10, 10, (4,), dtype=torch.int32)
        sw = torch.full((4, 1, 1, 1), 0.2)
        shifted = ns['shift_quantized_conv2d_bias'](bias, w, z)
        args = (8, 8, z, out_z, sx, sw, sy, (1, 1), (1, 1, 1, 1), (dilation, dilation), groups)
        out = ns['quantized_conv2d'](x, w, shifted, *args)
        centered = torch.nn.functional.pad(x.int() - z, (1, 1, 1, 1), value=0)
        ref = torch.nn.functional.conv2d(centered, w.int(), bias, dilation=dilation, groups=groups)
        ref = (ref.float() * (sx * sw / sy).view(1, -1, 1, 1) + out_z).round().clamp(-128, 127).to(torch.int8)
        assert torch.equal(out, ref)
        gpuargs = list(args)
        gpuargs[5] = sw.cuda()
        gpu = ns['quantized_conv2d'](x.cuda(), w.cuda(), shifted.cuda(), *gpuargs)
        assert torch.equal(out, gpu.cpu())
    passed('CPU/GPU convolution with zero-point padding and groups')
    # PyTorch's CPU INT32 convolution backend does not implement dilation>1.
    # Check the GPU simulation against a float64 exact-small-integer reference.
    dilation = 2
    centered = torch.nn.functional.pad(x.double() - z, (1, 1, 1, 1), value=0)
    ref = torch.nn.functional.conv2d(centered, w.double(), bias.double(), dilation=dilation, groups=groups)
    ref = (ref.float() * (sx * sw / sy).view(1, -1, 1, 1) + out_z).round().clamp(-128, 127).to(torch.int8)
    args = (8, 8, z, out_z, sx, sw.cuda(), sy, (1, 1), (1, 1, 1, 1), (2, 2), groups)
    gpu = ns['quantized_conv2d'](x.cuda(), w.cuda(), shifted.cuda(), *args)
    assert torch.equal(gpu.cpu(), ref)
    passed('GPU dilated convolution against independent float64 reference')

    # Q9: Conv+BN must agree in eval mode to floating-point tolerance.
    conv = torch.nn.Conv2d(3, 4, 3, padding=1, bias=False).eval()
    bn = torch.nn.BatchNorm2d(4).eval()
    bn.running_mean.copy_(torch.randn(4))
    bn.running_var.copy_(torch.rand(4) + 0.1)
    x = torch.randn(2, 3, 8, 8)
    ref = bn(conv(x))
    fused = ns['fuse_conv_bn'](conv, bn)
    torch.testing.assert_close(fused(x), ref, rtol=1e-5, atol=1e-6)
    passed('Conv-BN equivalence')

    # Three original numerical fixtures, without embedding plots in this CLI.
    import matplotlib
    matplotlib.use('Agg')
    ns['test_k_means_quantize']()
    ns['test_linear_quantize']()
    ns['test_quantized_fc']()
    passed('all three original course numerical fixtures')
    import matplotlib.pyplot as plt
    plt.close('all')

    # Actual bit packing, serialize, reopen, then reconstruct every tensor exactly.
    sizes = {}
    for bits in [8, 4, 2]:
        src = ROOT / f'checkpoints/kmeans_{bits}bit_qat.pth'
        with torch.serialization.safe_globals([Codebook]):
            ckpt = torch.load(src, map_location='cpu', weights_only=True)
        codebooks, state = ckpt['codebook'], ckpt['state_dict']
        bundle = {'bitwidth': bits, 'weights': {}, 'other': {k: v for k, v in state.items() if k not in codebooks}}
        payload_bytes = 0
        for name, cb in codebooks.items():
            labels = pack_labels(cb.labels, bits)
            bundle['weights'][name] = {'centroids': cb.centroids, 'labels': labels,
                'shape': list(state[name].shape), 'count': cb.labels.numel()}
            payload_bytes += labels.numel() + 4 * cb.centroids.numel()
        payload_bytes += sum(v.numel() * v.element_size() for v in bundle['other'].values())
        dest = ROOT / f'checkpoints/kmeans_{bits}bit_packed.pth'
        torch.save(bundle, dest)
        loaded = torch.load(dest, map_location='cpu', weights_only=True)
        restored = dict(loaded['other'])
        for name, item in loaded['weights'].items():
            labels = unpack_labels(item['labels'], bits, item['count'])
            restored[name] = item['centroids'][labels].view(item['shape'])
        assert state.keys() == restored.keys()
        assert all(torch.equal(state[k], restored[k]) for k in state)
        sizes[str(bits)] = {'packed_file_bytes': dest.stat().st_size,
            'packed_payload_bytes': payload_bytes, 'training_checkpoint_bytes': src.stat().st_size,
            'all_tensors_exact_roundtrip': True}
        passed(f'{bits}-bit packed checkpoint exact roundtrip')
    (ROOT / 'results/storage.json').write_text(json.dumps(sizes, indent=2), encoding='utf-8')
    result = {'passed': len(checks), 'checks': checks, 'all_passed': True}
    (ROOT / 'results/verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    verify()
