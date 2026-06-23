# lora-training

## 一、LoRA

### 1. LoRA 是什么，有什么用

**LoRA（Low-Rank Adaptation，低秩适配）** 是一种参数高效微调（PEFT）方法，由微软在 2021 年提出。其核心思想是在冻结大模型原始权重的前提下，只训练少量额外引入的低秩参数，用极小的开销实现对模型的定制化微调。

**主要用途：**

- **大幅降低训练成本**：可训练参数量通常仅为原模型的 0.1%~1%，显存占用显著下降，使得在消费级显卡上微调大模型成为可能。
- **风格 / 领域定制**：用于让模型学习特定画风（如 Stable Diffusion 的角色、画风 LoRA）、特定领域知识（如法律、医疗问答）、特定语气或人格（如 AI 角色扮演）。
- **多任务复用**：一个基座模型可挂载多个 LoRA 适配器，按需切换，无需为每个任务保存完整的模型副本。
- **快速迭代**：训练速度快、产物体积小（通常几十 MB ~ 几百 MB），便于分发与部署。

> 典型应用场景：Stable Diffusion / SDXL 画风与角色 LoRA、LLaMA / Qwen / ChatGLM 等大语言模型的领域微调、Whisper 语音识别方言适配等。

---

### 2. 是否需要和模型匹配？

**需要严格匹配。** LoRA 适配器是依附于某一具体基座模型（Base Model）训练得到的，它记录的只是相对于该基座权重的「增量」\(\Delta W\)。因此使用时必须满足：

1. **架构一致**：LoRA 注入的层（如 attention 的 q/k/v/o projection）必须与基座模型结构对应。
2. **基座一致**：训练时用的基座权重与推理时加载的基座应当是同一份（或同一版本的衍生，如 fp16 / bf16 之间通常可兼容，但不同量化方案之间可能不兼容）。
3. **维度一致**：LoRA 的秩 \(r\)、alpha、target_modules 等超参需与训练时保持一致，否则无法正确加载。

> 如果基座不匹配，轻则输出乱码、效果退化，重则直接报错无法加载。

【**厂家没有发布匹配的 LoRA 时，常见应对方案**】

- **自己训练**：下载对应的基座模型权重，使用少量高质量数据自行训练 LoRA（详见下节）。这是最通用、效果最可控的方式。
- **使用通用基座 LoRA**：在社区（Civitai、HuggingFace、LibLib 等）搜索第三方用户为同款基座训练的相近主题 LoRA，但需注意版权与许可协议。
- **换用已适配的基座模型**：如果目标基座生态匮乏，可考虑迁移到 LoRA 生态更成熟的基座（如 SD 1.5、SDXL、LLaMA 系列、Qwen 系列等）。
- **基座模型微调替代**：若训练资源充足，也可对基座做全量微调或使用 QLoRA、DoRA 等变体，但成本更高。
- **基座转换（谨慎使用）**：部分工具支持在不同但相近架构间迁移 LoRA（如 SD 1.5 → SDXL 的某些转换脚本），但通常会损失效果，仅作为临时方案。

---

### 3. 怎么自己训练一个？

#### 3.1 训练通用流程

1. **准备基座模型**：从 HuggingFace / Civitai 等下载目标基座权重。
2. **准备数据集**：
   - 图像 LoRA：准备 15~100 张高质量主题图（建议多种角度、光照、背景），配以对应的触发词描述（caption）。
   - 文本 LoRA：准备指令-回复对（JSONL / Alpaca 格式），通常 1k~10k 条高质量样本即可。
3. **配置训练超参**：设置 rank（r）、alpha、learning rate、steps、batch size、target_modules 等。
4. **启动训练**：使用训练框架执行训练，监控 loss。
5. **测试与调优**：加载生成的 `.safetensors` / `.bin` 文件到推理管线，评估效果，必要时调整数据或超参重训。
6. **导出与分发**：保存为标准格式（通常为 safetensors），即可分享或部署。

#### 3.2 常见训练工具

| 工具 | 适用模型类型 | 特点 |
|------|------------|------|
| **[kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)** | Stable Diffusion 1.5 / SDXL / SD3 | Kohya 系列的**底层训练脚本**，支持 LoRA / LoCon / LoRA-FA 等，灵活但需命令行操作 |
| **[Kohya's GUI (bmaltais/kohya_ss)](https://github.com/bmaltais/kohya_ss)** | SD 1.5 / SDXL / SD3 | 基于 sd-scripts 的**官方图形界面封装**，社区最广泛使用的 SD 系列 LoRA 训练工具；一键安装、可视化参数配置、数据集/标签管理、自动打标集成，新手友好 |
| **[LoRA-Easy-Training-Scripts](https://github.com/deruu/LoRA-Easy-Training-Scripts)** | SD / SDXL | sd-scripts 的另一套第三方 GUI 封装，界面简洁，适合新手 |
| **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** | LLaMA / Qwen / ChatGLM / Mistral 等主流 LLM | 一站式 LLM 微调框架，支持 LoRA / QLoRA / DPO / 全量微调，WebUI 操作，文档完善 |
| **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)** | 各类主流 LLM | 配置驱动（YAML），功能丰富，社区活跃，适合进阶用户 |
| **[PEFT (HuggingFace)](https://github.com/huggingface/peft)** | 各类 HF 悉式模型 | 官方底层库，提供 LoRA / DoRA / IA³ 等算法实现，灵活但需自行编写训练脚本 |
| **[Unsloth](https://github.com/unslothai/unsloth)** | LLaMA / Mistral / Qwen / Gemma 等 | 训练速度优化显著（2~5×），显存占用低，免费版支持常见模型 |
| **[ms-swift (魔搭)](https://github.com/modelscope/swift)** | Qwen 系列等 ModelScope 模型 | 阿里魔搭社区出品，中文生态友好，支持多种微调方法 |
| **[EveryDream2](https://github.com/visionmanifest/EveryDream2)** | SD 1.5 / SDXL | 图像 LoRA 训练 GUI，适合画师与爱好者 |
| **[ai-toolkit (Ostris)](https://github.com/ostris/ai-toolkit)** | FLUX.1/2、SDXL、SD1.5、Wan2、Ace Step 等多模态 | 当前**支持基座最全**的扩散模型微调套件，FLUX 系列 LoRA 训练社区首选；GUI + CLI 双模式，自动分桶/缩放，支持断点续训，MIT 协议 |

#### 3.3 训练经验小贴士

- **数据质量 > 数据数量**：少量高质量样本远胜海量噪声数据。
- **rank 选择**：画风/角色 LoRA 建议 r=16~32；LLM 领域适配 r=8~64 即可，过高易过拟合。
- **alpha 通常等于 rank 或 rank/2**：用于控制 LoRA 权重的缩放强度。
- **学习率**：LoRA 一般 1e-4 ~ 5e-5，过大易发散，过小收敛慢。
- **保留验证集**：训练中定期出图 / 推理，观察是否过拟合，及时 early stop。
- **触发词唯一**：为 LoRA 设定一个独特的触发词（如 `mychar_style`），避免与基座已有概念冲突。

---
