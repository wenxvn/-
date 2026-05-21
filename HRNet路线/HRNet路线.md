
---

# 一、源头论文：HRNet 高分辨率路线

## 1. Deep High-Resolution Representation Learning for Human Pose Estimation，CVPR 2019

这是整条路线的源头论文，也就是 **HRNet for human pose estimation**。它的核心贡献是：不像 ResNet、Hourglass 那样先降分辨率再恢复，而是从头到尾保持高分辨率分支，并逐步加入低分辨率分支进行并行多尺度融合。这样可以让关键点 heatmap 更精确，尤其适合人体关键点这种位置敏感任务。([arXiv][1])

这篇你必须精读。后面的 Lite-HRNet、Dite-HRNet、X-HRNet、Greit-HRNet 等，基本都是围绕“HRNet 很强但计算贵”这个问题做轻量化。

---

## 2. Deep High-Resolution Representation Learning for Visual Recognition / HRNetV2，TPAMI 2021

这篇可以理解为 HRNet 的通用视觉版本。它把 HRNet 从姿态估计扩展到语义分割、目标检测等 dense prediction 任务，并系统化了 HRNetV1、HRNetV2、HRNetV2p 等变体。([IEEE Computer Society][2])

它不是专门的轻量化姿态论文，但对理解 HRNet 家族结构非常重要。你写综述时可以把它放在“高分辨率表征基础网络”小节，而不是“轻量化方法”小节。

---

## 3. HigherHRNet: Scale-Aware Representation Learning for Bottom-Up Human Pose Estimation，CVPR 2020

HigherHRNet 是 HRNet 在 **bottom-up 多人姿态估计**上的扩展。它针对 bottom-up 方法难以处理小人、尺度变化的问题，引入高分辨率特征金字塔、多分辨率监督和多分辨率聚合。([arXiv][3])

这篇不是 Lite-HRNet 的直接前身，因为它走的是 bottom-up 多人路线，而 Lite-HRNet 主要是 top-down 轻量 backbone 路线。但它属于 HRNet 高分辨率姿态估计家族，做综述时应作为旁支保留。

---

# 二、核心轻量化路线：从 HRNet 到 Lite-HRNet

## 4. EfficientHRNet: Efficient and Scalable High-Resolution Networks for Real-Time Multi-Person 2D Human Pose Estimation，2020/2021

EfficientHRNet 将 EfficientNet 的复合缩放思想与 HigherHRNet 结合，用于实时多人 2D 姿态估计。它更偏 **bottom-up + 边缘设备实时推理**，论文报告了在 Jetson Xavier 等设备上的速度和效率优势。([arXiv][4])

它和 Lite-HRNet 的区别是：EfficientHRNet 更关心 bottom-up 多人实时推理；Lite-HRNet 更关心把 HRNet backbone 本身做轻。因此它属于“HRNet 高效化”路线，但不是 Lite-HRNet 的直接改进。

---

## 5. Lite-HRNet: A Lightweight High-Resolution Network，CVPR 2021

这是你这条路线的核心论文。Lite-HRNet 发现：直接把 ShuffleNet block 放进 HRNet 虽然有效，但 1×1 pointwise convolution 会成为计算瓶颈。于是它提出 **Conditional Channel Weighting, CCW**，用更轻的条件通道加权来替代昂贵的 1×1 卷积，同时利用 HRNet 多分辨率分支之间的信息进行通道和尺度交互。([CVF开放存取][5])

这篇应该作为你的核心 baseline。它的意义是：第一次比较系统地回答了“HRNet 如何轻量化而不完全丢掉高分辨率优势”。

---

## 6. Human Pose Estimation Based on Lite HRNet with Coordinate Attention，ICSP 2022

这篇是在 Lite-HRNet 上加入 **Coordinate Attention**。思路是：Lite-HRNet 已经轻量，但人体关键点强依赖空间位置，普通通道注意力不够显式，因此加入坐标方向的信息编码，增强关键点定位能力。([ResearchGate][6])

这篇属于“Lite-HRNet + 注意力机制”的早期改进。重要性低于 Lite-HRNet 和 Dite-HRNet，但你做“注意力增强类轻量 HRNet”小节时可以放进去。

---

# 三、动态建模与全局上下文：解决 Lite-HRNet 表达能力不足

## 7. Dite-HRNet: Dynamic Lightweight High-Resolution Network for Human Pose Estimation，IJCAI 2022

Dite-HRNet 是 Lite-HRNet 后非常重要的一篇。它指出 HRNet 类网络虽然多尺度强，但存在两个问题：计算复杂度高，以及对关节之间长距离依赖建模不足。它提出 **Dynamic Split Convolution** 和 **Adaptive Context Modeling**，组成动态多尺度上下文块和动态全局上下文块。([IJCAI][7])

这篇应该放在 Lite-HRNet 后面精读。你可以把它理解为：Lite-HRNet 主要解决“轻”，Dite-HRNet 进一步解决“轻的同时怎么补全局上下文”。

---

## 8. Dynamic Context Modeling Based Lightweight High-Resolution Network for Dense Prediction，EAAI 2024

这篇可以看成 Dite-HRNet 思路的进一步泛化版本。它提出 **Dynamic-HRNet**，用于 dense prediction，包括人体姿态估计和语义分割。核心仍然是动态分裂卷积和自适应上下文建模，目标是在保持高分辨率表征的同时增强局部/全局上下文。([科学直达][8])

它不是单纯的姿态估计论文，而是 dense prediction backbone 论文。但如果你的研究关注“轻量高分辨率 backbone”，它值得纳入。

---

## 9. HRNeXt: High-Resolution Context Network for Crowd Pose Estimation，IEEE TMM 2023

HRNeXt 针对拥挤和遮挡场景，提出 **Global Feed-Forward Network, GFFN** 和 **Dynamic Feed-Forward Network, DFFN**，用于在高分辨率表征中引入更丰富的上下文信息。官方代码说明中也强调它希望成为 HRNet、HRFormer 等 backbone 的替代方案，在参数量和计算量上更有效。([ResearchGate][9])

这篇不是传统意义上的“轻量 HRNet”，但它和 Dite-HRNet 同属“高分辨率 + 上下文建模”路线。做遮挡、CrowdPose、OCHuman 时尤其值得看。

---

# 四、注意力与 Transformer 化路线

## 10. HRFormer: High-Resolution Transformer for Dense Prediction，NeurIPS 2021

HRFormer 把 HRNet 的多分辨率并行结构和 Transformer 结合起来，用局部窗口 self-attention 来降低 Transformer 在高分辨率特征上的计算开销。它验证了在姿态估计、语义分割等 dense prediction 任务上的有效性。([NeurIPS Proceedings][10])

它不属于轻量 CNN 路线，但属于“HRNet 高分辨率表征的 Transformer 化”。你可以把它作为 Lite-HRNet 路线的相邻分支：Lite-HRNet 追求轻量 CNN，HRFormer 追求高分辨率 Transformer。

---

## 11. MTPose: Human Pose Estimation with High-Resolution Multi-scale Transformers，2022

MTPose 也是高分辨率 + Transformer 的方向。它认为 HRNet 虽然保持高分辨率，但 CNN 的局部卷积难以捕获长距离依赖，于是构建基于 High-Resolution Multi-scale Transformers 的姿态估计框架。([施普林格在线][11])

这篇可以和 HRFormer、Dite-HRNet 放在同一章讨论：它们都在解决“高分辨率网络的全局建模不足”。

---

## 12. X-HRNet: Towards Lightweight Human Pose Estimation with Spatially Unidimensional Self-Attention，ICME 2022

X-HRNet 是 Lite-HRNet 的一个重要轻量化改进方向。它引入 **Spatially Unidimensional Self-Attention, SUSA**，用空间一维 self-attention 思路替代或缓解 Lite-HRNet 中的高成本计算，从而进一步降低计算负担。相关论文和后续工作都把它作为 Lite-HRNet、Dite-HRNet 之后的轻量 HRNet baseline。([IEEE Computer Society][12])

这篇应放在“注意力替代卷积 / 轻量 self-attention”类别中。它和 Dite-HRNet 的区别是：Dite-HRNet 偏动态卷积和上下文建模，X-HRNet 偏轻量 self-attention。

---

# 五、多维权重、分组权重、空间权重路线

## 13. An Improved Lightweight High-Resolution Network Based on Multi-Dimensional Weighting for Human Pose Estimation / MDW-HRNet，Scientific Reports 2023

这篇在 Lite-HRNet 基础上提出 **MDW-HRNet**。它认为 Lite-HRNet 的特征提取尺度较单一，信息交互通道不足，因此引入多维加权、全局上下文建模、多通道和多尺度信息交互。([PubMed][13])

这篇属于 Lite-HRNet 的直接改进论文。你读它时重点看：它到底在哪些位置替换 Lite-HRNet 模块，以及提升是否来自注意力/权重设计，还是来自更大的计算量。

---

## 14. Greit-HRNet: Grouped Lightweight High-Resolution Network for Human Pose Estimation，ACCV 2024

Greit-HRNet 是较新的轻量 HRNet 改进。它认为已有 channel weighting 和 spatial weighting 方法难以保持权重一致性和全局空间信息，于是提出 **Grouped Channel Weighting, GCW** 和 **Global Spatial Weighting, GSW**，并结合 Large Kernel Attention 提升效率。论文报告在 COCO 和 MPII 上优于一些轻量高分辨率网络。([arXiv][14])

这篇可以看成 Lite-HRNet 的“分组通道权重 + 全局空间权重”升级版。它和 MDW-HRNet 都属于权重/注意力增强路线，但 Greit-HRNet 更强调分组稳定性和全局空间建模。

---

# 六、二值化、硬件友好与极限部署路线

## 15. BiHRNet: A Binary High-Resolution Network for Human Pose Estimation，arXiv 2023

BiHRNet 是 HRNet 二值化方向。它把权重和激活二值化为 ±1，以适应资源受限设备；同时设计了新的损失函数、信息重建 bottleneck 和多尺度 basic block，来缓解二值化导致的精度下降。([arXiv][15])

这篇适合放在“模型压缩 / 二值网络 / 极限轻量化”部分。它和 Lite-HRNet 的区别是：Lite-HRNet 是结构轻量化，BiHRNet 是数值表示压缩。

---

## 16. HF-HRNet: A Simple Hardware Friendly High-Resolution Network，IEEE TCSVT 2024

HF-HRNet 关注 **hardware-friendly** 的高分辨率网络设计，目标是让高分辨率结构更适合实际硬件执行。它不一定只服务于人体姿态估计，但属于高分辨率网络高效化的重要旁支。([ACM Digital Library][16])

如果你的研究目标是部署到端侧硬件、NPU、GPU 或嵌入式设备，这篇值得看；如果你只做算法 AP 提升，它优先级可以低一些。

---

# 七、2024—2025 年轻量 HRNet 改进论文

## 17. EL-HRNet: Human Pose Estimation Based on Efficient and Lightweight High-Resolution Network，Sensors 2024

EL-HRNet 是 2024 年的轻量高分辨率姿态估计模型。论文报告其模型大约 5M 参数、2.0 GFLOPs，并在 COCO2017 validation 上取得 67.1 AP。([PMC][17])

这篇属于比较典型的“在 Lite-HRNet / HRNet 基础上做轻量模块替换”的工作。你读它时要重点检查它和 Lite-HRNet、Dite-HRNet 的公平对比：输入尺寸、训练策略、检测框来源、FLOPs 计算方式是否一致。

---

## 18. MS-HRNet: Multi-Scale High-Resolution Network for Human Pose Estimation，Journal of Supercomputing 2024

MS-HRNet 针对 HRNet 结构复杂、参数多、单纯加深加宽不一定有效的问题，提出更简洁高效的 HRNet 框架，并加强多尺度特征提取。([施普林格在线][18])

它不一定是“极致轻量”论文，但属于“高分辨率网络结构重设计”路线。适合放在“多尺度结构优化”小节。

---

## 19. HR-LiteNet: Lightweight High-Performance Pose Recognition Network，2024

HR-LiteNet 构建在高分辨率架构之上，引入深度可分离卷积、Ghost module 和 CBAM 注意力模块，用于减少参数和计算复杂度，同时尽量保持精度。([AIMS Press][19])

这篇比较偏应用型和工程型。它的创新点不如 Lite-HRNet、Dite-HRNet 根本，但适合归到“Ghost / depthwise / attention 轻量模块替换”类别。

---

## 20. Lightweight and Efficient High-Resolution Network for Human Pose Estimation / LE-HRNet，IJACSA 2024

这篇提出 LE-HRNet，核心包括 Ghost module、Multi-Scale Coordinate Attention Mechanism, MCAM，以及 Cross-Resolution Multi-Scale Feature Fusion Module, CMFFM。它的目标是在低参数量下提升关键点检测能力和跨分辨率融合效率。([科学与信息组织][20])

它和 HR-LiteNet、EL-HRNet 很接近，都属于“Ghost/注意力/融合模块替换”的轻量化工程改造。写综述时不要把它们当成完全不同范式，而应归为同一小类。

---

## 21. LENet: A Lightweight and Efficient High-Resolution Network for Human Pose Estimation，IEEE Access 2025

LENet 是 2025 年左右的轻量高分辨率人体姿态估计论文，公开检索结果显示其题名为 “A Lightweight and Efficient High-Resolution Network for Human Pose Estimation”，并有 IEEE Access 接收/作者版信息。([ResearchGate][21])

这篇目前我能确认的是它属于轻量高分辨率姿态估计路线，但公开摘要细节不如 Lite-HRNet、Dite-HRNet、Greit-HRNet 清楚。综述中可以列入近年工作，但不建议作为核心 baseline。

---

## 22. EPNet: Efficient Pooling High-Resolution Network for Human Pose Estimation，2025

EPNet 是 2025 年的 Efficient Pooling High-Resolution Network，检索结果显示其发表于 IoTAAI 2025，题目明确指向人体姿态估计。([语义学者][22])

目前公开信息相对有限。你可以先把它列入“2025 新近轻量 HRNet 变体”，等拿到全文后再判断它是结构创新、pooling 替换，还是局部模块微调。

---

## 23. SD-HRNet: A Lightweight High-Resolution Network for Human Pose Estimation Based on Spatial Decoupling，Multimedia Systems 2025

SD-HRNet 通过空间解耦和轻量高分辨率设计改进姿态估计，目标是提升效率与性能平衡。公开出版信息显示它发表于 Multimedia Systems，2025 年 10 月上线。([施普林格在线][23])

这篇属于较新的 Lite-HRNet 后续变体。它适合放在“空间解耦 / shared-weight / 轻量结构重设计”类别中。

---

# 八、从多分支 HRNet 走向单分支轻量化的延伸路线

## 24. LGM-Pose: A Lightweight Global Modeling Network for Real-Time Human Pose Estimation，arXiv 2025

LGM-Pose 很有意思，因为它不是继续加复杂多分支，而是批评当前轻量 top-down 方法大多依赖多分支并行 CNN，容易有结构冗余和高延迟。它提出近似单分支的轻量全局建模网络，用来提高实时姿态估计中的全局上下文能力。([arXiv][24])

这篇可以作为你综述的“反向趋势”：前面很多方法都在轻量化 HRNet 多分支结构，而 LGM-Pose 试图绕开多分支冗余，转向单分支全局建模。它不算严格 HRNet 变体，但和 Lite-HRNet 路线的问题意识高度相关。

---

# 九、可作为补充但不一定是主线的论文

这些论文和 HRNet 高分辨率姿态估计有关，但不一定都是 Lite-HRNet 的核心继承者。你可以放在综述的“相关扩展”里。

| 论文                                                                                                    | 为什么相关                                                                                       | 建议处理                |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------- |
| L-HRNet: A Lightweight High-Resolution Network for Human Pose Estimation                              | 题名和检索记录显示属于轻量 HRNet 姿态估计，但公开信息较少。([语义学者][25])                                               | 先列入附录，拿到全文后再决定是否主读  |
| DMLNet: Densely Connected and Multi-Scale Lightweight High-Resolution Human Pose Estimation Network   | 2025 预印本，提出 densely connected 和 multi-scale lightweight high-resolution 结构。([欧洲公共医学中心][26]) | 作为新近 preprint 关注    |
| DE-HRNet: Detail Enhanced High-Resolution Network for Human Pose Estimation                           | 重点是细节增强和尺度变化，不是纯轻量化。([PLOS][27])                                                            | 可放在“高分辨率细节增强”旁支     |
| HRPoseFormer: High-Resolution Transformer for Human Pose Estimation via Multi-Scale Token Aggregation | 高分辨率 Transformer 姿态方向，和 HRFormer/MTPose 接近。([SciSpace][28])                                 | 作为 Transformer 扩展阅读 |
| LCFFNet: Lightweight Cross-Scale Feature Fusion Network                                               | 轻量跨尺度融合人体姿态估计，和 Dite-HRNet/HRNet 轻量思想相关，但不一定是 HRNet 结构直接继承。([科学直达][29])                     | 只在“跨尺度融合轻量化”小节引用    |

---

# 总结成一张路线图

| 阶段              | 代表论文                                                       | 核心问题                                                    |
| --------------- | ---------------------------------------------------------- | ------------------------------------------------------- |
| HRNet 源头        | HRNet 2019、HRNetV2 2021                                    | 如何一直保持高分辨率表征                                            |
| Bottom-up 高分辨率  | HigherHRNet、EfficientHRNet                                 | 多人、小人、尺度变化、实时性                                          |
| 轻量 HRNet 核心     | Lite-HRNet                                                 | 如何把 HRNet backbone 做轻                                   |
| 动态/上下文增强        | Dite-HRNet、Dynamic-HRNet、HRNeXt                            | 轻量后全局建模不足怎么办                                            |
| 注意力/Transformer | HRFormer、MTPose、X-HRNet                                    | 用 self-attention 或轻量注意力补长距离依赖                           |
| 权重/空间建模         | MDW-HRNet、Greit-HRNet                                      | 改进通道权重、空间权重、多尺度权重                                       |
| 压缩与硬件友好         | BiHRNet、HF-HRNet                                           | 二值化、硬件部署、极限资源                                           |
| 近年模块改进          | EL-HRNet、MS-HRNet、HR-LiteNet、LE-HRNet、LENet、EPNet、SD-HRNet | Ghost、depthwise、coordinate attention、spatial decoupling |
| 反向延伸            | LGM-Pose                                                   | 摆脱多分支冗余，转向单分支轻量全局建模                                     |

---

# 推荐你的阅读顺序

第一批必须精读：

1. **HRNet 2019**
2. **Lite-HRNet 2021**
3. **Dite-HRNet 2022**
4. **X-HRNet 2022**
5. **Greit-HRNet 2024**
6. **LGM-Pose 2025**

第二批按方向读：

* 做 **bottom-up 多人实时**：HigherHRNet、EfficientHRNet。
* 做 **遮挡/拥挤场景**：HRNeXt、Dite-HRNet、DE-HRNet。
* 做 **移动端部署**：Lite-HRNet、BiHRNet、HF-HRNet、EL-HRNet、LE-HRNet。
* 做 **Transformer/全局建模**：HRFormer、MTPose、HRPoseFormer、LGM-Pose。
* 做 **模块改进型论文综述**：MDW-HRNet、HR-LiteNet、MS-HRNet、SD-HRNet、EPNet、LENet。

写论文综述时，最好的结构不是按年份堆论文，而是按下面这几个技术问题组织：

> **高分辨率表征为什么有效 → HRNet 为什么重 → Lite-HRNet 如何轻量化 → 轻量化后全局上下文不足 → 动态卷积/注意力/Transformer 如何补偿 → 极限部署如何进一步压缩。**

[1]: https://arxiv.org/abs/1902.09212?utm_source=chatgpt.com "Deep High-Resolution Representation Learning for Human Pose Estimation"
[2]: https://www.computer.org/csdl/journal/tp/2021/10/09052469/1iFLFnPx47S?utm_source=chatgpt.com "Deep High-Resolution Representation Learning for Visual ..."
[3]: https://arxiv.org/abs/1908.10357?utm_source=chatgpt.com "HigherHRNet: Scale-Aware Representation Learning for Bottom-Up Human Pose Estimation"
[4]: https://arxiv.org/abs/2007.08090?utm_source=chatgpt.com "EfficientHRNet: Efficient Scaling for Lightweight High ..."
[5]: https://openaccess.thecvf.com/content/CVPR2021/html/Yu_Lite-HRNet_A_Lightweight_High-Resolution_Network_CVPR_2021_paper.html?utm_source=chatgpt.com "Lite-HRNet: A Lightweight High-Resolution Network"
[6]: https://www.researchgate.net/publication/360830898_Human_Pose_Estimation_Based_on_Lite_HRNet_with_Coordinate_Attention?utm_source=chatgpt.com "Human Pose Estimation Based on Lite HRNet with Coordinate ..."
[7]: https://www.ijcai.org/proceedings/2022/153?utm_source=chatgpt.com "Dite-HRNet: Dynamic Lightweight High-Resolution ..."
[8]: https://www.sciencedirect.com/science/article/abs/pii/S0952197623018262?utm_source=chatgpt.com "Dynamic context modeling based lightweight high ..."
[9]: https://www.researchgate.net/publication/368763101_HRNeXt_High-Resolution_Context_Network_for_Crowd_Pose_Estimation?utm_source=chatgpt.com "High-Resolution Context Network for Crowd Pose Estimation"
[10]: https://proceedings.neurips.cc/paper/2021/hash/3bbfdde8842a5c44a0323518eec97cbe-Abstract.html?utm_source=chatgpt.com "High-Resolution Vision Transformer for Dense Predict"
[11]: https://link.springer.com/article/10.1007/s11063-022-10794-w?utm_source=chatgpt.com "MTPose: Human Pose Estimation with High-Resolution Multi ..."
[12]: https://www.computer.org/csdl/proceedings-article/icme/2022/09859751/1G9DJ2F9nAA?utm_source=chatgpt.com "X-HRNet: Towards Lightweight Human Pose Estimation ..."
[13]: https://pubmed.ncbi.nlm.nih.gov/37142612/?utm_source=chatgpt.com "An improved lightweight high-resolution network based on ..."
[14]: https://arxiv.org/abs/2407.07389?utm_source=chatgpt.com "Greit-HRNet: Grouped Lightweight High-Resolution Network for Human Pose Estimation"
[15]: https://arxiv.org/abs/2311.10296?utm_source=chatgpt.com "BiHRNet: A Binary high-resolution network for Human Pose Estimation"
[16]: https://dl.acm.org/doi/10.1109/tcsvt.2024.3377365?utm_source=chatgpt.com "HF-HRNet: A Simple Hardware Friendly High-Resolution ..."
[17]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11154558/?utm_source=chatgpt.com "Human Pose Estimation Based on Efficient and Lightweight ..."
[18]: https://link.springer.com/article/10.1007/s11227-024-06125-6?utm_source=chatgpt.com "MS-HRNet: multi-scale high-resolution network for human ..."
[19]: https://aimspress.com/article/id/65b7994cba35de421cfe95cd?utm_source=chatgpt.com "Lightweight high-performance pose recognition network"
[20]: https://thesai.org/Publications/ViewPaper?Code=IJACSA&Issue=8&SerialNo=24&Volume=15&utm_source=chatgpt.com "Lightweight and Efficient High-Resolution Network for ..."
[21]: https://www.researchgate.net/publication/388716646_LENet_A_Lightweight_and_Efficient_High-Resolution_Network_for_Human_Pose_Estimation?utm_source=chatgpt.com "(PDF) LENet: A Lightweight and Efficient High-Resolution ..."
[22]: https://www.semanticscholar.org/paper/EPNet%3A-Efficient-Pooling-High-Resolution-Network-Liang-Ni/1c1169bfa5ef00b47a701f7cb26ea95801e4c0b0?utm_source=chatgpt.com "EPNet: Efficient Pooling High-Resolution Network for Human ..."
[23]: https://link.springer.com/article/10.1007/s00530-025-02021-y?utm_source=chatgpt.com "SD-HRNet: a lightweight high-resolution network for human ..."
[24]: https://arxiv.org/html/2506.04561v2?utm_source=chatgpt.com "LGM-Pose: A Lightweight Global Modeling Network for ..."
[25]: https://www.semanticscholar.org/paper/L-HRNet%3A-A-Lightweight-High-Resolution-Network-for-Liu-Hua/969f2da07799241f1b28027946fa98ed7b359a40?utm_source=chatgpt.com "L-HRNet: A Lightweight High-Resolution Network for Human ..."
[26]: https://europepmc.org/article/ppr/ppr1109072?utm_source=chatgpt.com "DMLNet:Densely Connected and Multi-Scale Lightweight ..."
[27]: https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0325540&utm_source=chatgpt.com "Detail enhanced high-resolution network for human pose ..."
[28]: https://scispace.com/authors/xiao-wei-yu-1g84eej1ab?utm_source=chatgpt.com "Xiao Wei Yu | 3 Publications | 1 Citations | Related Authors"
[29]: https://www.sciencedirect.com/science/article/abs/pii/S0893608024008888?utm_source=chatgpt.com "LCFFNet: A Lightweight Cross-scale Feature Fusion ..."
