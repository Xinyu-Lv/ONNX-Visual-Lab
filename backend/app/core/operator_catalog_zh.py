"""Chinese metadata, categories, and searchable aliases for ONNX operators."""

from __future__ import annotations

CATEGORIES: list[str] = [
    "基础数学",
    "激活",
    "卷积与池化",
    "形状与重排",
    "矩阵",
    "索引与写入",
    "归约",
    "归一化",
    "图像与采样",
    "比较与逻辑",
    "类型与量化",
    "形状计算",
    "控制流",
    "Transformer 相关",
]

# op_type -> {zh_name, categories, aliases, summary_zh}
OPERATOR_ZH_METADATA: dict[str, dict] = {
    # --- 基础数学 ---
    "Add": {
        "zh_name": "逐元素加法",
        "categories": ["基础数学"],
        "aliases": ["加法", "相加", "残差相加", "broadcast add"],
        "summary_zh": "对两个张量执行支持广播的逐元素加法运算。",
    },
    "Sub": {
        "zh_name": "逐元素减法",
        "categories": ["基础数学"],
        "aliases": ["减法", "相减", "差值"],
        "summary_zh": "对两个张量执行支持广播的逐元素减法运算。",
    },
    "Mul": {
        "zh_name": "逐元素乘法",
        "categories": ["基础数学"],
        "aliases": ["乘法", "点乘", "缩放", "scale"],
        "summary_zh": "对两个张量执行支持广播的逐元素乘法运算。",
    },
    "Div": {
        "zh_name": "逐元素除法",
        "categories": ["基础数学"],
        "aliases": ["除法", "相除"],
        "summary_zh": "对两个张量执行支持广播的逐元素除法运算。",
    },
    "Pow": {
        "zh_name": "幂运算",
        "categories": ["基础数学"],
        "aliases": ["乘方", "幂", "指数幂"],
        "summary_zh": "计算底数张量的指定次幂（支持广播）。",
    },
    "Exp": {
        "zh_name": "自然指数",
        "categories": ["基础数学"],
        "aliases": ["指数", "e^x", "exp", "自然底数指数"],
        "summary_zh": "逐元素计算自然指数 y = e^x。",
    },
    "Log": {
        "zh_name": "自然对数",
        "categories": ["基础数学"],
        "aliases": ["对数", "ln", "log"],
        "summary_zh": "逐元素计算自然对数 y = ln(x)。",
    },
    "Sqrt": {
        "zh_name": "平方根",
        "categories": ["基础数学"],
        "aliases": ["开方", "根号"],
        "summary_zh": "逐元素计算输入张量的算术平方根。",
    },
    "Reciprocal": {
        "zh_name": "倒数",
        "categories": ["基础数学"],
        "aliases": ["求倒", "1/x"],
        "summary_zh": "逐元素计算输入张量的倒数 y = 1 / x。",
    },
    "Abs": {
        "zh_name": "绝对值",
        "categories": ["基础数学"],
        "aliases": ["abs", "绝对"],
        "summary_zh": "逐元素计算输入张量的绝对值。",
    },
    "Neg": {
        "zh_name": "取反",
        "categories": ["基础数学"],
        "aliases": ["负号", "相反数"],
        "summary_zh": "逐元素计算输入张量的相反数 y = -x。",
    },
    "Clip": {
        "zh_name": "区间裁剪",
        "categories": ["基础数学", "激活"],
        "aliases": ["截断", "限幅", "clamp", "relu6"],
        "summary_zh": "将张量每个元素限制在 [min, max] 闭区间内。",
    },
    "Floor": {
        "zh_name": "向下取整",
        "categories": ["基础数学"],
        "aliases": ["取整", "floor"],
        "summary_zh": "逐元素返回不大于输入的最大整数。",
    },
    "Ceil": {
        "zh_name": "向上取整",
        "categories": ["基础数学"],
        "aliases": ["ceil", "向上取整"],
        "summary_zh": "逐元素返回不小于输入的最小整数。",
    },

    # --- 激活 ---
    "Relu": {
        "zh_name": "线性整流激活",
        "categories": ["激活"],
        "aliases": ["relu", "激活函数", "整流"],
        "summary_zh": "逐元素计算 max(0, x)。",
    },
    "Sigmoid": {
        "zh_name": "Sigmoid 激活",
        "categories": ["激活"],
        "aliases": ["逻辑函数", "logistic", "概率映射"],
        "summary_zh": "逐元素将数值映射到 (0, 1) 区间：1 / (1 + exp(-x))。",
    },
    "Tanh": {
        "zh_name": "双曲正切激活",
        "categories": ["激活"],
        "aliases": ["tanh", "双曲正切"],
        "summary_zh": "逐元素计算双曲正切，输出范围 (-1, 1)。",
    },
    "LeakyRelu": {
        "zh_name": "带泄露 ReLU",
        "categories": ["激活"],
        "aliases": ["leaky", "lrelu"],
        "summary_zh": "负半轴保留 alpha 斜率的 ReLU 激活函数。",
    },
    "Gelu": {
        "zh_name": "高斯误差线性单元",
        "categories": ["激活", "Transformer 相关"],
        "aliases": ["gelu", "高斯激活"],
        "summary_zh": "Transformer 常用的平滑激活函数 x * Φ(x)。",
    },
    "Elu": {
        "zh_name": "指数线性单元",
        "categories": ["激活"],
        "aliases": ["elu"],
        "summary_zh": "负区间采用指数平滑过渡的激活函数。",
    },
    "Selu": {
        "zh_name": "自归一化指数线性单元",
        "categories": ["激活"],
        "aliases": ["selu"],
        "summary_zh": "带固定缩放系数 lambda 与 alpha 的自归一化激活函数。",
    },
    "PRelu": {
        "zh_name": "参数化 ReLU",
        "categories": ["激活"],
        "aliases": ["prelu", "可学习斜率"],
        "summary_zh": "负半轴斜率由输入权重张量决定的 ReLU。",
    },
    "Softmax": {
        "zh_name": "归一化指数分布",
        "categories": ["激活", "Transformer 相关"],
        "aliases": ["softmax", "概率分布", "注意力归一化"],
        "summary_zh": "沿指定轴将实数向量归一化为和为 1 的概率分布。",
    },

    # --- 卷积与池化 ---
    "Conv": {
        "zh_name": "卷积",
        "categories": ["卷积与池化"],
        "aliases": ["conv2d", "二维卷积", "深度卷积", "分组卷积", "dwconv", "点卷积", "1x1卷积"],
        "summary_zh": "使用滑动卷积核对输入特征图做局部感受野乘加融合，支持步长、填充、膨胀和分组。",
    },
    "ConvTranspose": {
        "zh_name": "转置卷积",
        "categories": ["卷积与池化", "图像与采样"],
        "aliases": ["转置卷积", "反卷积", "deconv", "deconvolution", "上采样", "upsample"],
        "summary_zh": "将输入特征与卷积核相乘后按步长散布并累加到更大空间尺寸，常用于上采样。",
    },
    "MaxPool": {
        "zh_name": "最大池化",
        "categories": ["卷积与池化"],
        "aliases": ["maxpool2d", "池化", "下采样"],
        "summary_zh": "在滑动窗口内取最大值进行空间下采样。",
    },
    "AveragePool": {
        "zh_name": "平均池化",
        "categories": ["卷积与池化"],
        "aliases": ["avgpool", "均值池化"],
        "summary_zh": "在滑动窗口内计算均值进行空间下采样。",
    },
    "GlobalAveragePool": {
        "zh_name": "全局平均池化",
        "categories": ["卷积与池化"],
        "aliases": ["gap", "全局均值池化"],
        "summary_zh": "对每个通道的整个空间维度求平均，输出 1×1 空间尺寸。",
    },

    # --- 形状与重排 ---
    "Reshape": {
        "zh_name": "形状重塑",
        "categories": ["形状与重排"],
        "aliases": ["reshape", "view", "变形", "重塑", "维度变换"],
        "summary_zh": "保持逻辑线性元素顺序不变，按目标 shape 重新划分张量维度（支持 -1 与 0 占位）。",
    },
    "Transpose": {
        "zh_name": "维度转置",
        "categories": ["形状与重排"],
        "aliases": ["transpose", "permute", "转置", "轴置换", "nchw转nhwc"],
        "summary_zh": "按照 perm 列表重新排列张量各个轴的顺序，会改变元素在内存中的相对顺序。",
    },
    "Flatten": {
        "zh_name": "展平",
        "categories": ["形状与重排"],
        "aliases": ["flatten", "拉平"],
        "summary_zh": "按指定 axis 将输入张量展平为二维矩阵。",
    },
    "Squeeze": {
        "zh_name": "压缩单维度",
        "categories": ["形状与重排"],
        "aliases": ["squeeze", "降维", "去1维"],
        "summary_zh": "移除张量中长度为 1 的指定轴。",
    },
    "Unsqueeze": {
        "zh_name": "插入单维度",
        "categories": ["形状与重排"],
        "aliases": ["unsqueeze", "升维", "增1维"],
        "summary_zh": "在指定轴位置插入长度为 1 的新维度。",
    },
    "Concat": {
        "zh_name": "张量拼接",
        "categories": ["形状与重排"],
        "aliases": ["concat", "cat", "拼接", "连接"],
        "summary_zh": "沿指定轴将多个张量依次首尾拼接。",
    },
    "Split": {
        "zh_name": "张量切分",
        "categories": ["形状与重排"],
        "aliases": ["split", "chunk", "切分", "拆分"],
        "summary_zh": "沿指定轴将一个张量拆分为多个输出张量。",
    },
    "Slice": {
        "zh_name": "张量切片",
        "categories": ["形状与重排"],
        "aliases": ["slice", "切片", "截取"],
        "summary_zh": "按起止索引、轴和步长截取输入张量的子区域。",
    },
    "Expand": {
        "zh_name": "广播扩展",
        "categories": ["形状与重排"],
        "aliases": ["expand", "broadcast", "扩展"],
        "summary_zh": "按 NumPy 广播规则将长度为 1 的维度复制到目标形状。",
    },
    "Tile": {
        "zh_name": "平铺复制",
        "categories": ["形状与重排"],
        "aliases": ["tile", "repeat", "平铺"],
        "summary_zh": "沿各轴按 repeats 次数整体重复复制张量。",
    },
    "Pad": {
        "zh_name": "边界填充",
        "categories": ["形状与重排"],
        "aliases": ["pad", "padding", "填充"],
        "summary_zh": "在张量各维度前后按常量、反射或边缘复制方式填充。",
    },
    "DepthToSpace": {
        "zh_name": "通道转空间",
        "categories": ["形状与重排", "图像与采样"],
        "aliases": ["深度转空间", "PixelShuffle", "像素重排", "上采样", "depth_to_space", "crd", "dcr"],
        "summary_zh": "将通道维度（Depth）按 blocksize×blocksize 分块重排到高宽空间维度（Space），常用于无参数高效上采样。",
    },
    "SpaceToDepth": {
        "zh_name": "空间转深度",
        "categories": ["形状与重排"],
        "aliases": ["PixelUnshuffle", "空间转通道", "下采样重排", "space_to_depth"],
        "summary_zh": "将高宽空间中的 blocksize×blocksize 局部块拆分并堆叠到通道维度，是 DepthToSpace (DCR) 的逆过程。",
    },

    # --- 矩阵 ---
    "MatMul": {
        "zh_name": "矩阵乘法",
        "categories": ["矩阵", "Transformer 相关"],
        "aliases": ["matmul", "矩阵乘", "bmm", "批量矩阵乘", "线性投影"],
        "summary_zh": "类似 NumPy matmul 的矩阵乘法，高维时支持前导批量维度广播。",
    },
    "Gemm": {
        "zh_name": "通用矩阵乘加",
        "categories": ["矩阵"],
        "aliases": ["gemm", "全连接", "linear", "fc"],
        "summary_zh": "计算 alpha * A' * B' + beta * C 的二维全连接乘加运算。",
    },
    "Einsum": {
        "zh_name": "爱因斯坦求和",
        "categories": ["矩阵"],
        "aliases": ["einsum", "爱因斯坦求和约定"],
        "summary_zh": "通过下标方程统一表达转置、内积、批量矩阵乘和张量缩并。",
    },

    # --- 索引与写入 ---
    "Gather": {
        "zh_name": "按索引查表收集",
        "categories": ["索引与写入"],
        "aliases": ["gather", "embedding", "查表", "索引提取"],
        "summary_zh": "沿指定轴根据 indices 提取切片并替换该轴维度。",
    },
    "GatherElements": {
        "zh_name": "按元素索引取值",
        "categories": ["索引与写入"],
        "aliases": ["逐元素坐标收集", "gather_elements", "按轴索引"],
        "summary_zh": "沿 axis 根据同秩索引张量逐点抓取元素。",
    },
    "GatherND": {
        "zh_name": "多维索引收集",
        "categories": ["索引与写入"],
        "aliases": ["gather_nd", "多维索引"],
        "summary_zh": "使用坐标元组列表从数据张量中抽取多维切片。",
    },
    "ScatterElements": {
        "zh_name": "逐元素散布写入",
        "categories": ["索引与写入"],
        "aliases": ["scatter_elements", "散布写"],
        "summary_zh": "沿指定轴将 updates 按索引写回输出副本。",
    },
    "ScatterND": {
        "zh_name": "多维散布写入",
        "categories": ["索引与写入"],
        "aliases": ["scatter_nd", "局部赋值"],
        "summary_zh": "按多维坐标向量将更新块写入或累加到张量中。",
    },
    "TopK": {
        "zh_name": "前 K 大/小值",
        "categories": ["索引与写入"],
        "aliases": ["topk", "排序取前k"],
        "summary_zh": "沿指定轴返回最大的（或最小的）K 个元素及其索引。",
    },
    "ArgMax": {
        "zh_name": "最大值索引",
        "categories": ["索引与写入"],
        "aliases": ["argmax", "最大下标"],
        "summary_zh": "沿指定轴返回最大值所在下标。",
    },
    "ArgMin": {
        "zh_name": "最小值索引",
        "categories": ["索引与写入"],
        "aliases": ["argmin", "最小下标"],
        "summary_zh": "沿指定轴返回最小值所在下标。",
    },

    # --- 归约 ---
    "ReduceSum": {
        "zh_name": "归约求和",
        "categories": ["归约"],
        "aliases": ["reducesum", "sum", "求和"],
        "summary_zh": "沿指定轴对元素求和归约。",
    },
    "ReduceMean": {
        "zh_name": "归约求均值",
        "categories": ["归约"],
        "aliases": ["reducemean", "mean", "平均"],
        "summary_zh": "沿指定轴对元素求算术平均。",
    },
    "ReduceMax": {
        "zh_name": "归约最大值",
        "categories": ["归约"],
        "aliases": ["reducemax", "max", "最大值"],
        "summary_zh": "沿指定轴求最大值。",
    },
    "ReduceMin": {
        "zh_name": "归约最小值",
        "categories": ["归约"],
        "aliases": ["reducemin", "min", "最小值"],
        "summary_zh": "沿指定轴求最小值。",
    },
    "ReduceL2": {
        "zh_name": "L2 范数归约",
        "categories": ["归约"],
        "aliases": ["l2norm", "模长"],
        "summary_zh": "沿指定轴计算平方和再开方。",
    },
    "ReduceProd": {
        "zh_name": "归约连乘",
        "categories": ["归约"],
        "aliases": ["prod", "连乘"],
        "summary_zh": "沿指定轴计算所有元素乘积。",
    },

    # --- 归一化 ---
    "BatchNormalization": {
        "zh_name": "批归一化",
        "categories": ["归一化"],
        "aliases": ["bn", "batchnorm", "批标准化"],
        "summary_zh": "按通道利用均值、方差和可学习仿射参数进行归一化。",
    },
    "LayerNormalization": {
        "zh_name": "层归一化",
        "categories": ["归一化", "Transformer 相关"],
        "aliases": ["ln", "layernorm", "层标准化"],
        "summary_zh": "在每个样本的最后若干维上做零均值单位方差归一化。",
    },
    "InstanceNormalization": {
        "zh_name": "实例归一化",
        "categories": ["归一化"],
        "aliases": ["in", "instancenorm"],
        "summary_zh": "对单个样本单个通道的空间维度独立归一化。",
    },
    "GroupNormalization": {
        "zh_name": "分组归一化",
        "categories": ["归一化"],
        "aliases": ["gn", "groupnorm"],
        "summary_zh": "将通道分成若干组后在组内空间维度做归一化。",
    },

    # --- 图像与采样 ---
    "Resize": {
        "zh_name": "图像缩放采样",
        "categories": ["图像与采样"],
        "aliases": ["上采样", "插值", "双线性插值", "最近邻", "resize", "upsample", "interpolate"],
        "summary_zh": "按 scales 或目标 sizes 使用 nearest/linear/cubic 插值调整特征图空间分辨率。",
    },
    "GridSample": {
        "zh_name": "网格重采样",
        "categories": ["图像与采样"],
        "aliases": ["gridsample", "网格采样", "双线性采样", "空间变换"],
        "summary_zh": "根据归一化采样网格坐标从特征图中双线性或最近邻插值采样。",
    },
    "RoiAlign": {
        "zh_name": "感兴趣区域对齐",
        "categories": ["图像与采样"],
        "aliases": ["roialign", "区域对齐"],
        "summary_zh": "目标检测中从特征图精确采样固定大小 ROI 特征。",
    },

    # --- 比较与逻辑 ---
    "Equal": {
        "zh_name": "相等比较",
        "categories": ["比较与逻辑"],
        "aliases": ["==", "equal"],
        "summary_zh": "逐元素判断 A == B 并输出布尔张量。",
    },
    "Greater": {
        "zh_name": "大于比较",
        "categories": ["比较与逻辑"],
        "aliases": [">", "greater"],
        "summary_zh": "逐元素判断 A > B 并输出布尔张量。",
    },
    "Less": {
        "zh_name": "小于比较",
        "categories": ["比较与逻辑"],
        "aliases": ["<", "less"],
        "summary_zh": "逐元素判断 A < B 并输出布尔张量。",
    },
    "Where": {
        "zh_name": "条件选择",
        "categories": ["比较与逻辑"],
        "aliases": ["where", "三目选择", "掩码选择"],
        "summary_zh": "根据布尔条件张量逐元素从 X 或 Y 中选择输出。",
    },
    "And": {
        "zh_name": "逻辑与",
        "categories": ["比较与逻辑"],
        "aliases": ["and", "与"],
        "summary_zh": "逐元素执行布尔逻辑与。",
    },
    "Or": {
        "zh_name": "逻辑或",
        "categories": ["比较与逻辑"],
        "aliases": ["or", "或"],
        "summary_zh": "逐元素执行布尔逻辑或。",
    },
    "Not": {
        "zh_name": "逻辑非",
        "categories": ["比较与逻辑"],
        "aliases": ["not", "非"],
        "summary_zh": "逐元素对布尔张量取反。",
    },

    # --- 类型与量化 ---
    "Cast": {
        "zh_name": "数据类型转换",
        "categories": ["类型与量化"],
        "aliases": ["cast", "类型转换", "转int8", "转fp16", "dtype转换"],
        "summary_zh": "直接按 C/IEEE 规则将张量元素转换为目标数值类型（无 scale/zero_point 仿射映射）。",
    },
    "QuantizeLinear": {
        "zh_name": "线性量化",
        "categories": ["类型与量化"],
        "aliases": ["quantize", "q", "量化"],
        "summary_zh": "通过 y = saturate(round(x / scale) + zero_point) 将浮点映射为低比特整数。",
    },
    "DequantizeLinear": {
        "zh_name": "线性反量化",
        "categories": ["类型与量化"],
        "aliases": ["dequantize", "dq", "反量化"],
        "summary_zh": "通过 y = (x - zero_point) * scale 将整数恢复为浮点。",
    },
    "QLinearConv": {
        "zh_name": "量化线性卷积",
        "categories": ["类型与量化", "卷积与池化"],
        "aliases": ["qconv", "int8卷积"],
        "summary_zh": "直接使用量化后输入、权重与各自 scale/zero_point 完成卷积并输出量化张量。",
    },
    "QLinearMatMul": {
        "zh_name": "量化矩阵乘法",
        "categories": ["类型与量化", "矩阵"],
        "aliases": ["qmatmul", "int8矩阵乘"],
        "summary_zh": "使用量化输入与量化参数直接执行整数矩阵乘法。",
    },

    # --- 形状计算 ---
    "Shape": {
        "zh_name": "获取形状",
        "categories": ["形状计算"],
        "aliases": ["shape", "维度大小"],
        "summary_zh": "返回输入张量的维度长度一维 INT64 向量。",
    },
    "Size": {
        "zh_name": "元素总数",
        "categories": ["形状计算"],
        "aliases": ["size", "numel"],
        "summary_zh": "返回输入张量标量元素总数。",
    },
    "Range": {
        "zh_name": "等差序列",
        "categories": ["形状计算"],
        "aliases": ["range", "arange"],
        "summary_zh": "根据 start、limit、delta 生成等差一维张量。",
    },
    "Constant": {
        "zh_name": "常量张量",
        "categories": ["形状计算"],
        "aliases": ["constant", "常量"],
        "summary_zh": "在计算图中输出固定常量值或稀疏张量。",
    },
    "ConstantOfShape": {
        "zh_name": "按形状生成常量",
        "categories": ["形状计算"],
        "aliases": ["full", "zeros_like", "ones_like"],
        "summary_zh": "根据输入 shape 向量填充生成指定常值的张量。",
    },

    # --- 控制流 ---
    "If": {
        "zh_name": "条件分支子图",
        "categories": ["控制流"],
        "aliases": ["if", "条件分支"],
        "summary_zh": "根据布尔条件执行 then_branch 或 else_branch 子图。",
    },
    "Loop": {
        "zh_name": "循环子图",
        "categories": ["控制流"],
        "aliases": ["loop", "while", "for循环"],
        "summary_zh": "按最大迭代次数和终止条件重复执行体子图。",
    },
    "Scan": {
        "zh_name": "序列扫描",
        "categories": ["控制流"],
        "aliases": ["scan", "rnn扫描"],
        "summary_zh": "沿序列维逐步应用子图并传递隐藏状态。",
    },

    # --- Transformer 相关 ---
    "Attention": {
        "zh_name": "多头注意力",
        "categories": ["Transformer 相关"],
        "aliases": ["attention", "mha", "自注意力", "注意力"],
        "summary_zh": "计算 Q/K/V 缩放点积多头注意力机制。",
    },
    "RotaryEmbedding": {
        "zh_name": "旋转位置编码",
        "categories": ["Transformer 相关"],
        "aliases": ["rope", "旋转编码"],
        "summary_zh": "在 Query/Key 向量对上施加与位置相关的旋转矩阵变换。",
    },
}
