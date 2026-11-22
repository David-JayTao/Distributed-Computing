"""完整中文化说明和显示文本，核查计算结构不变，保留原完成版。"""
import ast
import copy
import hashlib
import io
import json
import re
import tokenize
from pathlib import Path
from markdown_zh import LAB2, LAB3, LAB3_PROSE80

ROOT = Path(__file__).resolve().parents[1]
KERNEL = {'name': 'distributed-labs-cn', 'display_name': '分布式实验（本机 Python 3.11 · CUDA）', 'language': 'python'}

COMMENTS = {
'conv-bn-relu': '卷积、批归一化、ReLU 激活', 'maxpool': '最大池化',
'backbone:': '主干网络：', 'avgpool:': '平均池化：', 'classifier:': '分类器：',
'Move the data from CPU to GPU': '将数据从 CPU 移至 GPU',
'Reset the gradients (from the last iteration)': '清空上一轮迭代的梯度',
'Forward inference': '前向计算', 'Backward propagation': '反向传播',
'Update optimizer and LR scheduler': '更新优化器与学习率调度器',
'Inference': '推理', 'Convert logits to class indices': '将分类得分转换为类别编号',
'Update metrics': '更新统计指标',
'Keep exactly n-k entries if several weights equal the threshold.': '阈值处存在并列时，精确保留 n-k 个元素。',
'25 elements: 15 zeros, 10 nonzeros': '25 个元素：15 个零、10 个非零值',
'we only prune conv and fc weights': '只剪卷积层和全连接层的权重', 'restore': '恢复原始权重',
'Choose a scan-derived per-layer profile, then calibrate the large-layer budget': '根据扫描结果选择逐层配置，再校准大层的参数预算，',
'to 25% total effective FP32 size including unpruned BN and biases.': '使总有效 FP32 大小为原模型的 25%，包括未剪的 BN 与偏置。',
'load the best sparse model checkpoint to evaluate the final performance': '加载最佳稀疏模型，评估最终性能',
"firstly, let's restore the model weights to the original dense version": '首先恢复原始稠密模型权重',
'and check the validation accuracy': '并检查验证准确率',
'YOUR CODE STARTS HERE': '已完成的实现开始', 'YOUR CODE ENDS HERE': '已完成的实现结束',
'sanity check of provided prune_ratio': '检查提供的剪枝比例是否合法',
'note that for the ratios, it affects the previous conv output and next': '注意：剪枝比例同时影响前一卷积的输出和下一',
'conv input, i.e., conv0 - ratio0 - conv1 - ratio1-...': '卷积的输入，即 conv0 - ratio0 - conv1 - ratio1-...',
'convert float to list': '将统一浮点比例转换为逐层列表',
'we prune the convs in the backbone with a uniform ratio': '对主干中的卷积使用统一剪枝比例',
'prevent overwrite': '避免覆盖原模型', 'we only apply pruning to the backbone features': '只对主干特征层进行剪枝',
'apply pruning. we naively keep the first k channels': '执行剪枝：暂时直接保留前 k 个通道',
'same as next_conv.in_channels': '与下一卷积的输入通道数相同',
'prune the output of the previous conv and bn': '裁切前一卷积及其 BN 层的输出通道',
'prune the input of the next conv (hint: just one line of code)': '裁切下一卷积的输入通道（提示：一行代码）',
'function to sort the channels from important to non-important': '将通道按重要性从高到低排序',
'compute the importance for each input channel': '计算每个输入通道的重要性',
'do not modify the original model': '保持原模型不变',
'fetch all the conv and bn layers from the backbone': '获取主干中全部卷积层和 BN 层',
'iterate through conv layers': '遍历卷积层',
'each channel sorting index, we need to apply it to:': '同一个通道排序索引必须同时应用于：',
'- the output dimension of the previous conv': '- 前一卷积的输出维度', '- the previous BN layer': '- 前一 BN 层',
'- the input dimension of the next conv (we compute importance here)': '- 下一卷积的输入维度（在此计算重要性）',
'note that we always compute the importance according to input channels': '注意：始终按下一卷积的输入通道计算重要性',
'sorting from large to small': '按重要性从大到小排序',
'apply to previous conv and its following bn': '将排序应用于前一卷积及其后的 BN',
'apply to the next conv input (hint: one line of code)': '将排序应用于下一卷积的输入（提示：一行代码）',
'make sure accuracy does not change after sorting, since it is': '排序应保持准确率不变，因为这是',
'equivalent transform': '等价变换', 'pruned-out ratio': '被删除的通道比例',
'Original CPU batch=1 experiment; three independent repetitions for variability.': '沿用 CPU batch=1 的实验，独立重复三组以观察波动。',
'Dependencies are installed with requirements.txt, outside the notebook.': '依赖已在 Notebook 外通过 requirements.txt 安装。',
'Keep normal TLS certificate verification.': '保持正常的 TLS 证书验证。',
'Quantile on a deterministic strided sample only initializes centers;': '确定性步长采样的分位数仅用于初始化中心；',
'assignment and center updates always use every weight.': '标签分配和中心更新始终使用全部权重。',
'train() steps once per batch; T_max therefore counts batches.': 'train() 每个 batch 更新一次调度器，因此 T_max 按 batch 计数。',
'float64 represents the signed int32 limits exactly for bias clipping.': '用 float64 精确表示有符号 int32 的边界，再截断偏置。',
'Preserve the course min/max convention for ordinary tensors and fixtures.': '普通张量及原题测试保持课程的最小/最大值约定。',
'A constant nonzero tensor needs a nondegenerate range including zero.': '非零常数张量需要一个包含零的非退化范围。',
'Completed implementation': '已完成的实现', 'End implementation': '实现结束',
'hint: one line of code for calculating scale': '提示：一行代码计算缩放系数',
'hint: one line of code for calculating zero_point': '提示：一行代码计算零点',
'clip the zero_point to fall in [quantized_min, quantized_max]': '将零点截断到 [quantized_min, quantized_max]',
'convert from float to int using round()': '使用 round() 将浮点零点转换为整数',
'we just assume values in weight are symmetric': '假设权重数值关于零对称',
'we also always make zero_point 0 for weight': '权重量化始终取零点为 0',
'hint: one line of code': '提示：一行代码',
'Step 1: integer-based fully-connected (8-bit multiplication with 32-bit accumulation)': '第 1 步：整数全连接（8 位乘法、32 位累加）',
'use 32-b MAC for simplicity': '为简化实现，使用 32 位整数乘加',
'current version pytorch does not yet support integer-based linear() on GPUs': '课程的 GPU 路径不支持整数 linear()，使用浮点模拟',
'Step 2: scale the output': '第 2 步：对输出重新缩放',
'hint: 1. scales are floating numbers, we need to convert output to float as well': '提示 1：尺度为浮点数，输出也应先转为浮点数',
'2. the shape of weight scale is [oc, 1, 1, 1] while the shape of output is [batch_size, oc]': '提示 2：权重尺度形状为 [oc,1,1,1]，全连接输出形状为 [batch_size,oc]',
'Step 3: shift output by output_zero_point': '第 3 步：加上输出零点 output_zero_point',
'Make sure all value lies in the bitwidth-bit range': '确保所有值位于指定位宽的整数范围内',
'Step 1: calculate integer-based 2d convolution (8-bit multiplication with 32-bit accumulation)': '第 1 步：整数二维卷积（8 位乘法、32 位累加）',
'current version pytorch does not yet support integer-based conv2d() on GPUs': '课程的 GPU 路径不支持整数 conv2d()，使用浮点模拟',
'hint: this code block should be the very similar to quantized_linear()': '提示：这部分应与 quantized_linear() 的实现类似',
'2. the shape of weight scale is [oc, 1, 1, 1] while the shape of output is [batch_size, oc, height, width]': '提示 2：权重尺度形状为 [oc,1,1,1]，卷积输出形状为 [batch_size,oc,height,width]',
'modified from https://mmcv.readthedocs.io/en/latest/_modules/mmcv/cnn/utils/fuse_conv_bn.html': '改编自 https://mmcv.readthedocs.io/en/latest/_modules/mmcv/cnn/utils/fuse_conv_bn.html',
'fuse the batchnorm into conv layers': '将 BN 融合进卷积层',
'sanity check, no BN anymore': '正确性检查：融合后不应再有 BN 层',
'the accuracy will remain the same after fusion': '融合前后准确率应保持一致',
'Force the first input to the documented image interval [0,1].': '将第一层输入固定为约定的图像范围 [0,1]。',
'current version Pytorch does not support IntTensor as nn.Parameter': '整数张量不能作为需要梯度的 nn.Parameter，故使用缓冲区',
'current version PyTorch does not support integer-based MaxPool': '课程实现以浮点包装器执行最大池化',
'current version PyTorch does not support integer-based AvgPool': '课程实现以浮点包装器执行平均池化',
'we use int8 quantization, which is quite popular': '采用常用的 int8 量化',
'should not happen': '正常情况下不应进入此分支',
'finally, quantized the classifier': '最后量化分类器',
'hint: you need to convert the original fp32 input of range (0, 1)': '提示：将原始范围 (0,1) 的 FP32 输入',
'into int8 format of range (-128, 127)': '转换到范围 (-128,127) 的 int8 表示',
}

DOCS = {
'get_sparsity': '计算给定张量的稀疏度：零元素数/元素总数 = 1 - 非零元素数/元素总数。',
'get_model_sparsity': '计算整个模型的稀疏度：零参数数/参数总数 = 1 - 非零参数数/参数总数。',
'get_num_parameters': '计算模型参数总数。count_nonzero_only=True 时只统计非零权重。',
'get_model_size': '计算模型大小，单位为位。data_width 为每个元素的位数；若支持 count_nonzero_only，则为 True 时只统计非零权重。',
'fine_grained_prune': '幅值剪枝：按四舍五入后的目标数量生成掩码，稳定处理阈值处的并列。已有零值不能变成非零值，因此本就更稀疏的张量至少满足目标稀疏度；此时掩码保留数与实际非零数可能不同。',
'get_num_channels_to_keep': '计算剪枝后保留的通道数，保留比例为 1-prune_ratio。',
'channel_prune': '对主干的各卷积层执行通道剪枝。prune_ratio 可为统一浮点比例，也可为逐层比例列表。',
'k_means_quantize': '一维 Lloyd K-means。排序中心之间的中点用于分配标签，避免 N×K 的 GPU 距离矩阵。小教学张量使用课程库；完整层采用相同的平方距离目标、确定性分位数初始化，最多执行 80 次全量权重更新；空簇保留原中心。',
'update_codebook': '固定标签，按更新后的同簇权重均值更新中心；空簇保留旧中心。',
'linear_quantize': '按照 r=S(q-Z) 量化：先缩放、舍入和加零点，在浮点域截断，再安全转换为窄整数。',
'get_quantization_scale_and_zero_point': '计算浮点张量 fp_tensor 在 bitwidth 位量化时的尺度与零点。返回浮点 scale 和整数 zero_point。',
'linear_quantize_feature': '量化特征张量 fp_tensor，位宽由 bitwidth 指定。返回量化张量、浮点尺度与整数零点。',
'get_quantization_scale_for_weight': '计算单个权重子张量的量化尺度。weight 为浮点权重，bitwidth 为整数位宽；返回浮点尺度。',
'linear_quantize_weight_per_channel': '逐输出通道量化权重 tensor。每个输出通道独立确定尺度，位宽为 bitwidth；返回整数权重、尺度张量和固定为 0 的零点。',
'linear_quantize_bias_per_output_channel': '逐输出通道量化一维浮点偏置。bias_scale=input_scale*weight_scale，quantized_bias=fp_bias/bias_scale。weight_scale 可为浮点数或逐通道浮点张量，input_scale 为浮点数；返回 int32 偏置、偏置尺度和零点 0。',
'shift_quantized_linear_bias': '将全连接输入零点预先合入偏置：shifted_quantized_bias=quantized_bias-Linear(input_zero_point,quantized_weight)。输入为 int32 偏置、int8 权重和整数输入零点，返回 int32 修正偏置。',
'shift_quantized_conv2d_bias': '将卷积输入零点预先合入偏置：shifted_quantized_bias=quantized_bias-Conv(input_zero_point,quantized_weight)。输入为 int32 偏置、int8 权重和整数输入零点，返回 int32 修正偏置。',
'quantized_linear': '量化全连接层。input、weight 为 int8；bias 为修正后的 int32 偏置或 None。feature_bitwidth、weight_bitwidth 指定输入输出及权重位宽；input_zero_point、output_zero_point 为整数零点；input_scale、output_scale 为浮点尺度，weight_scale 为逐输出通道浮点尺度张量。返回 int8 输出特征。',
'quantized_conv2d': '量化二维卷积。input、weight 为 int8；bias 为修正后的 int32 偏置或 None。feature_bitwidth、weight_bitwidth 指定输入输出及权重位宽；input_zero_point、output_zero_point 为整数零点；input_scale、output_scale 为浮点尺度，weight_scale 为逐输出通道浮点尺度张量。stride、padding、dilation、groups 分别为步幅、四侧填充、空洞率与分组数。返回量化 int8 输出特征。',
}

DISPLAY = {
'Python:':'Python 解释器：', 'Dependencies:':'依赖版本：', 'Downloading with verified TLS:':'通过正常 TLS 验证下载：',
'Loaded:':'已加载：', '* Test fine_grained_prune()':'* 检查细粒度剪枝 fine_grained_prune()',
'* Test k_means_quantize()':'* 检查 K-means 量化 k_means_quantize()', '* Test linear_quantize()':'* 检查线性量化 linear_quantize()',
'* Test quantized_fc()':'* 检查量化全连接层 quantized_fc()', '* Test passed.':'* 检查通过。', '* Test failed.':'* 检查失败。',
'target sparsity:':'目标稀疏度：', 'sparsity before pruning:':'剪枝前稀疏度：', 'sparsity after pruning:':'剪枝后稀疏度：',
'sparsity of pruning mask:':'剪枝掩码稀疏度：', 'dense model has accuracy=':'稠密模型准确率=',
'dense model has size=':'稠密模型大小=', 'Histogram of Weights':'权重直方图', 'density':'概率密度',
'Sensitivity Curves: Validation Accuracy vs. Pruning Sparsity':'敏感度曲线：验证准确率与剪枝稀疏度',
'top-1 accuracy':'Top-1 准确率', 'Scan-derived calibrated sparsities:':'根据扫描校准后的各层稀疏度：',
'After pruning with sparsity dictionary':'按稀疏度字典完成剪枝', 'The sparsity of each layer becomes':'各层剪枝后的稀疏度',
'Sparse model has size=':'稀疏模型大小=', 'Sparse model has accuracy=':'稀疏模型准确率=',
'% of dense model size':'%（相对稠密模型大小）', 'before fintuning':'（微调前）', 'after fintuning':'（微调后）',
'* Check passed. Right MACs for the pruned model.':'* 检查通过：剪枝模型的 MACs 正确。',
'pruned model has accuracy=':'剪枝模型准确率=', 'Before sorting...':'排序前……', 'After sorting...':'排序后……',
'sorted model has accuracy=':'排序模型准确率=', '* Check passed.':'* 检查通过。',
'Sorting max absolute logit error:':'排序前后分类得分的最大绝对误差：',
' * Without sorting...':' * 不进行排序……', ' * With sorting...':' * 进行排序……',
'Channel reductions / speedup:':'通道模型的减少比例与加速比：',
'Model           Accuracy   Params      FP32 MiB  MACs       CPU ms':'模型            准确率     参数量      FP32 MiB  MACs       CPU 毫秒',
'target bitwidth:':'目标位宽：', ' bits':' 位', 'num unique values before k-means quantization:':'K-means 量化前的不同数值数量：',
'num unique values after  k-means quantization:':'K-means 量化后的不同数值数量：',
'zero point:':'零点：', 'scale:':'缩放系数：', 'batch size:':'批大小：', 'input channels:':'输入通道数：', 'output channels:':'输出通道数：',
'loading checkpoint':'正在加载预训练权重', 'fp32 model has accuracy=':'FP32 模型准确率=', 'fp32 model has size=':'FP32 模型大小=',
'Note that the storage for codebooks is ignored when calculating the model size.':'注意：此处计算理想模型大小时忽略码本开销。',
'k-means quantizing model into ':'使用 K-means 将模型量化为 ', '-bit k-means quantized model has size=':' 位 K-means 量化模型大小=',
'-bit k-means quantized model has accuracy=':' 位 K-means 量化模型准确率=', '-bit QAT best:':' 位量化感知训练最佳准确率：',
'-bit QAT epoch ':' 位量化感知训练第 ', 'Before conv-bn fusion: backbone length':'卷积与 BN 融合前的主干长度：',
'After conv-bn fusion: backbone length':'卷积与 BN 融合后的主干长度：', 'Accuracy of the fused model=':'融合模型准确率=',
'int8 model has accuracy=':'INT8 模型准确率=', 'original tensor':'原始张量', 'pruned tensor':'剪枝后的张量',
'original weight':'原始权重', 'original input':'原始输入', 'original output':'原始输出',
'quantized weight':'量化权重', 'quantized input':'量化输入', 'quantized output':'量化输出',
'reconstructed weight':'重构权重', 'reconstructed input':'重构输入', 'reconstructed output':'重构输出',
'reconstructed tensor':'重构张量', 'reconstructed bias':'重构偏置', 'original bias':'原始偏置',
'quantized bias':'量化偏置', 'quantized tensor':'量化张量', 'k-means quantized tensor':'K-means 量化张量',
'linear quantized tensor':'线性量化张量',
}


def source(cell):
    return ''.join(cell['source'])


def strip_presentation(text):
    return re.sub(r'\n# 中文显示配置开始.*?# 中文显示配置结束\n', '\n', text, flags=re.S)


def computational_ast(text):
    """忽略文档字符串与显示常量，但保护所有名字、运算、结构和数值。"""
    tree = ast.parse(strip_presentation(text))
    class Scrub(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                return ast.copy_location(ast.Constant(value='<字符串>'), node)
            return node
    return ast.dump(Scrub().visit(tree), include_attributes=False)


def translate_code(text):
    tree = ast.parse(text)
    docs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and ast.get_docstring(node, clean=False):
            expr = node.body[0].value
            assert node.name in DOCS, f'未翻译文档字符串：{node.name}'
            docs[(expr.lineno, expr.col_offset)] = DOCS[node.name]
    tokens = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        value = token.string
        if token.type == tokenize.COMMENT:
            for old, new in sorted(COMMENTS.items(), key=lambda p: -len(p[0])):
                if old in value:
                    value = value.replace(old, new)
        elif token.type == tokenize.STRING:
            if token.start in docs:
                value = repr(docs[token.start])
            else:
                # 仅翻译已列出的显示提示；文件名、URL、数据字典键和标识符保留。
                for old, new in sorted(DISPLAY.items(), key=lambda p: -len(p[0])):
                    value = value.replace(old, new)
        # Python 3.11 的 tokenize 将 f-string 作为一个 STRING；表达式不做词级替换。
        tokens.append(token._replace(string=value))
    translated = tokenize.untokenize(tokens)
    assert computational_ast(text) == computational_ast(translated), '中文化改变了计算结构'
    return translated


def build(lab):
    folder = ROOT / ('Exp2-Pruning' if lab == 2 else 'Exp3')
    original = folder / f'09024211_刘酝潇_Lab{lab}.ipynb'
    nb = json.loads(original.read_text(encoding='utf-8'))
    mapping = LAB2 if lab == 2 else LAB3
    for i, cell in enumerate(nb['cells']):
        old = source(cell)
        if cell['cell_type'] == 'markdown':
            if i in mapping:
                text = mapping[i]
                if lab == 2 and i == 65:
                    text += '\n\n**本次选择与实测：**' + old.split('**本次选择与实测：**', 1)[1]
                cell['source'] = text + '\n'
            elif lab == 3 and i == 80:
                for a, b in LAB3_PROSE80.items():
                    old = old.replace(a, b)
                cell['source'] = old
            if i == 1 and lab == 2:
                cell['source'] = old.replace('exp2-pruning 内核', '“分布式实验（本机 Python 3.11 · CUDA）”内核')
        elif cell['cell_type'] == 'code':
            cell['source'] = translate_code(old)
            if i == 8:
                cell['source'] += '\n# 中文显示配置开始\nplt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]\nplt.rcParams["axes.unicode_minus"] = False\n# 中文显示配置结束\n'
            cell['outputs'] = []
            cell['execution_count'] = None
    nb['metadata']['kernelspec'] = copy.deepcopy(KERNEL)
    nb['metadata']['translation'] = {'language': 'zh-CN', 'source_file': original.name,
        'source_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
        'computational_ast_preserved': True, 'note': '仅翻译阅读与显示文本；增加中文字体配置；不改变算法、数值参数与单元顺序。'}
    dest = folder / f'09024211_刘酝潇_Lab{lab}_中文版.ipynb'
    dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8', newline='\n')
    if lab == 3:
        (folder / 'lab3_中文版.py').write_text('# -*- coding: utf-8 -*-\n' + '\n\n'.join(
            f'# %% 原课程单元 {i}\n' + source(c) for i,c in enumerate(nb['cells']) if c['cell_type']=='code'), encoding='utf-8', newline='\n')
    print('已生成：', dest.name)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=int, choices=[2, 3])
    args = parser.parse_args()
    for lab in ([args.lab] if args.lab else [2, 3]):
        build(lab)
