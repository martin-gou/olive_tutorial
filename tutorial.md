# Olive 源码学习教程

这份文档解释 Olive 是怎么从配置运行 pass workflow 的，重点对应你跑过的命令：

```bash
olive optimize \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --precision int4 \
  --output_path models/qwen
```

先记住一句话：

```text
Olive 不是单个量化算法。
Olive 是一个 workflow engine：输入模型 -> 按配置创建 pass -> 顺序执行 pass -> 缓存中间模型 -> 导出最终模型。
```

你的这条命令最终不是“直接把 Qwen 变 ONNX”，而是被翻译成一个 workflow：

```text
Hugging Face Qwen
  -> Gptq pass
  -> ModelBuilder pass
  -> ONNX Runtime GenAI model package
```

## 1. 先看整体结构

Olive 的核心分层是：

```text
CLI layer
  olive optimize / olive run
  负责把命令行参数变成 workflow config

Config layer
  RunConfig / RunPassConfig / ModelConfig / SystemConfig
  负责校验和标准化配置

Engine layer
  Engine
  负责选择 accelerator、展开 pass config、缓存、顺序执行 pass

Pass layer
  Pass / Gptq / ModelBuilder / OnnxConversion / ...
  负责真正做一次模型变换

System layer
  LocalSystem / Docker / PythonEnvironment / target system
  负责在哪里执行 pass 或 evaluation

Model layer
  HfModelHandler / ONNXModelHandler / PyTorchModelHandler
  负责描述模型路径、类型、附加文件和加载方式
```

可以画成：

```text
olive optimize args
    |
    v
workflow dict
    |
    v
RunConfig
    |
    v
Engine
    |
    v
Pass.generate_config()
    |
    v
Pass(...)
    |
    v
host.run_pass(pass, model_config, output_path)
    |
    v
Pass.run()
    |
    v
Pass._run_for_config()
    |
    v
new ModelHandler
```

## 2. 你的命令实际生成了什么

你运行：

```bash
olive optimize \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --precision int4 \
  --output_path models/qwen
```

Olive 会在当前工作目录下生成缓存：

```text
.olive-cache/default_workflow/
```

这里的“当前工作目录”是你执行 `olive optimize` 时所在的目录，不是最终输出模型目录。

如果你当时在：

```text
/Users/gouguotao/nxp/Olive
```

缓存就在：

```text
/Users/gouguotao/nxp/Olive/.olive-cache/default_workflow
```

不是：

```text
/Users/gouguotao/nxp/Olive/models/qwen/.olive-cache
```

最重要的文件是：

```text
.olive-cache/default_workflow/olive_config.json
```

它记录 Olive 最终运行的 workflow config。你的情况大致是：

```json
{
  "input_model": {
    "type": "hfmodel",
    "config": {
      "model_path": "Qwen/Qwen2.5-0.5B-Instruct"
    }
  },
  "passes": {
    "gptq": [
      {
        "type": "Gptq",
        "config": {
          "bits": 4,
          "sym": true
        }
      }
    ],
    "model_builder": [
      {
        "type": "ModelBuilder",
        "config": {
          "precision": "int4",
          "int4_block_size": 32,
          "int4_accuracy_level": 4,
          "int4_op_types_to_quantize": ["MatMul", "Gather"]
        }
      }
    ]
  },
  "systems": {
    "local_system": {
      "type": "LocalSystem",
      "accelerators": [
        {
          "execution_providers": ["CPUExecutionProvider"]
        }
      ]
    }
  },
  "target": "local_system",
  "output_dir": "models/qwen"
}
```

所以这次不是 pruning，也不是任意自动搜索；主要是两步：

```text
Gptq: PyTorch/HF 侧 INT4 权重量化
ModelBuilder: 用 onnxruntime-genai 构建最终 ONNX GenAI 包
```

## 3. `olive optimize` 到 workflow config 的链条

入口文件：

```text
olive/cli/optimize.py
```

主类：

```python
class OptimizeCommand(BaseOliveCLICommand):
    def run(self):
        return self._run_workflow()
```

关键方法：

```python
def _get_run_config(self, tempdir: str) -> dict[str, Any]:
    config = deepcopy(TEMPLATE)

    self._validate_arguments()

    config["input_model"] = get_input_model_config(self.args)
    self.is_hf_model = config["input_model"]["type"].lower() == "hfmodel"

    passes_config = self._build_passes_config()
    config["passes"] = passes_config

    self._add_data_config(config)
    self._update_system_config(config)

    set output_dir / log level
    return config
```

也就是说，`olive optimize` 是一个 convenience command。它根据你的 CLI 参数自动拼出 workflow。

### 3.1 input_model 怎么来

`--model_name_or_path Qwen/Qwen2.5-0.5B-Instruct` 经过 `get_input_model_config(self.args)` 变成：

```json
{
  "type": "hfmodel",
  "config": {
    "model_path": "Qwen/Qwen2.5-0.5B-Instruct"
  }
}
```

这表示 Olive 会用 `HfModelHandler` 描述这个输入模型。

### 3.2 passes 怎么来

核心在：

```python
def _build_passes_config(self) -> dict[str, Any]:
    passes_config = OrderedDict()

    if self._enable_gptq_pass():
        passes_config["gptq"] = self._get_gptq_pass_config()

    if self._enable_model_builder_pass():
        passes_config["model_builder"] = self._get_model_builder_pass_config()

    ...
    return passes_config
```

每个 pass 都有两类函数：

```text
_enable_xxx_pass()
  判断这个 pass 要不要加入 workflow

_get_xxx_pass_config()
  生成这个 pass 的配置
```

你的命令为什么会启用 GPTQ：

```python
def _enable_gptq_pass(self) -> bool:
    provider = ExecutionProvider(self.args.provider)
    precision = Precision(self.args.precision)
    return (
        self.is_hf_model
        and self._is_pt_quantized_precision(precision)
        and provider != ExecutionProvider.OpenVINOExecutionProvider
    )
```

你满足：

```text
input 是 HF model
precision 是 int4
provider 默认是 CPUExecutionProvider，不是 OpenVINO
```

所以启用 `Gptq`。

你的命令为什么会启用 ModelBuilder：

```python
def _enable_model_builder_pass(self) -> bool:
    provider = ExecutionProvider(self.args.provider)
    return (
        self.is_hf_model
        and provider != ExecutionProvider.OpenVINOExecutionProvider
        and self.args.exporter == "model_builder"
    )
```

`_validate_arguments()` 里会默认设置：

```python
if self.args.exporter is None and self.args.modality == "text":
    self.args.exporter = "model_builder"
```

所以你没有写 `--exporter`，但默认就是 `model_builder`。

### 3.3 pass config 是怎么生成的

GPTQ config：

```python
def _get_gptq_pass_config(self) -> dict[str, Any]:
    precision = Precision(self.args.precision)
    bits = 4
    gptq_config = {
        "type": "Gptq",
        "bits": bits,
        "sym": precision == Precision.INT4
    }
    if self.args.block_size is not None:
        gptq_config["group_size"] = self.args.block_size
    return gptq_config
```

ModelBuilder config：

```python
def _get_model_builder_pass_config(self) -> dict[str, Any]:
    config = {
        "type": "ModelBuilder",
        "precision": "int4"
    }

    config["int4_block_size"] = 32
    config["int4_accuracy_level"] = 4
    config["int4_op_types_to_quantize"] = ["MatMul", "Gather"]
    config["extra_options"] = ...

    return config
```

如果你加：

```bash
--block_size 64
```

会影响：

```text
Gptq.group_size = 64
ModelBuilder.int4_block_size = 64
```

如果你加：

```bash
--extra_mb_options int4_op_types_to_quantize=MatMul
```

会进入 ModelBuilder 的 `extra_options`，具体是否覆盖/传递取决于 ModelBuilder pass 的实现。

### 3.4 system config 怎么来

`_update_system_config()` 根据 `--provider` 和 `--device` 生成 system：

```python
config["systems"]["local_system"] = {
    "type": "LocalSystem",
    "accelerators": [
        {
            "execution_providers": ["CPUExecutionProvider"]
        }
    ],
}

config["target"] = "local_system"
```

这表示：

```text
pass 默认在 local host 执行
target 也是 local_system
accelerator 是 CPUExecutionProvider
```

如果你用 QNN AOT，逻辑会改成 PythonEnvironment：

```python
if provider == QNNExecutionProvider and enable_aot:
    config["systems"]["qnn_system"] = {
        "type": "PythonEnvironment",
        "python_environment_path": self.args.qnn_env_path,
        ...
    }
    config["target"] = "qnn_system"
```

## 4. workflow config 到 Engine 的链条

入口：

```text
olive/workflows/run/run.py
```

关键函数：

```python
def run(run_config, ...):
    package_config = OlivePackageConfig.parse_file_or_obj(package_config)
    run_config: RunConfig = RunConfig.parse_file_or_obj(run_config)
    return run_engine(package_config, run_config)
```

`RunConfig.parse_file_or_obj()` 会把 dict / JSON / YAML 解析成强类型配置。

配置类在：

```text
olive/workflows/run/config.py
```

核心字段：

```python
class RunConfig(NestedConfig):
    workflow_id: str
    input_model: ModelConfig
    systems: Optional[dict[str, SystemConfig]]
    data_configs: list[DataConfig]
    evaluators: Optional[dict[str, OliveEvaluatorConfig]]
    engine: RunEngineConfig
    passes: dict[str, list[RunPassConfig]]
```

注意 `passes` 的类型：

```python
passes: dict[str, list[RunPassConfig]]
```

所以配置可以写成：

```json
"passes": {
  "gptq": {
    "type": "Gptq",
    "config": {"bits": 4}
  }
}
```

也可以写成：

```json
"passes": {
  "gptq": [
    {
      "type": "Gptq",
      "config": {"bits": 4}
    }
  ]
}
```

`RunConfig.patch_passes()` 会把 dict 形式自动包成 list：

```python
if isinstance(passes_config, dict):
    values["passes"][name] = [passes_config]
```

这就是为什么 `olive_config.json` 里很多 pass 是 list。

### 4.1 Engine 创建

`run_engine()` 里：

```python
engine = run_config.engine.create_engine(package_config, workflow_id)
engine.cache.cache_olive_config(olive_config)
```

`RunEngineConfig.create_engine()` 会创建 `Engine`：

```python
return Engine(
    **config,
    olive_config=olive_config,
    cache_config=cache_config,
    workflow_id=workflow_id,
)
```

默认 cache：

```python
cache_dir = ".olive-cache"
```

这就是 `.olive-cache/default_workflow` 的来源。

### 4.2 accelerator 创建

`run_engine()` 继续：

```python
accelerator_spec = create_accelerator(
    engine.target_config,
    skip_supported_eps_check=target_not_used,
    is_ep_required=is_ep_required,
)
```

它会根据 target system 生成：

```text
AcceleratorSpec(accelerator_type=cpu, execution_provider=CPUExecutionProvider)
```

后续每个 pass 的 `generate_config()` 都会拿到这个 `accelerator_spec`。

### 4.3 把 passes 放进 engine

```python
engine.set_input_passes_configs(run_config.passes)
```

到这里为止，pass 还没执行。只是把用户配置保存到 engine：

```python
self.input_passes_configs = pass_configs
```

## 5. Engine 怎样 configure pass

核心文件：

```text
olive/engine/engine.py
```

不做 search 时，关键方法是：

```python
def _compute_no_search_pass_configs(self, accelerator_spec):
    self.computed_passes_configs.clear()

    for name, passes_configs in self.input_passes_configs.items():
        pass_config = validate_config(passes_configs[0].model_dump(), RunPassConfig)

        pass_cls = self.olive_config.import_pass_module(pass_config.type)
        pass_config.config = pass_cls.generate_config(
            accelerator_spec,
            pass_config.config,
            {},
            True,
        )
        self.computed_passes_configs[name] = pass_config
```

这里就是“根据配置 configure pass”的最核心位置。

它做了四件事：

```text
1. 从 workflow 里拿一个 RunPassConfig
2. 根据 pass_config.type 找到 pass class，例如 "Gptq" -> Gptq
3. 调 pass_cls.generate_config(...)
4. 把用户 config + pass 默认值 + accelerator 信息合成最终 config object
```

最后得到：

```text
self.computed_passes_configs
```

这才是本次真正要跑的 pass 配置。

### 5.1 为什么不是直接用 JSON config？

因为 pass 的配置不是简单 dict。Olive 会做：

```text
类型校验
默认值补全
路径参数标准化
search 参数展开或固定
根据 accelerator 选择默认值
条件默认值解析
```

所以流程必须经过：

```text
pass_cls.generate_config()
```

不能直接把 JSON dict 丢给 pass 执行。

## 6. Pass.generate_config() 做了什么

源码：

```text
olive/passes/olive_pass.py
```

核心链条：

```python
Pass.generate_config(...)
  -> get_config_params(...)
     -> get_config_class(...)
        -> default_config(...)
           -> pass_cls._default_config(accelerator_spec)
        -> create_config_class(...)
     -> validate_config(...)
     -> _resolve_config(...)
     -> _init_fixed_and_search_params(...)
  -> config_class.model_validate(...)
```

解释成中文：

```text
1. pass class 先声明自己支持哪些参数：
   _default_config(accelerator_spec)

2. Olive 用这些参数动态创建一个 Pydantic config class：
   create_config_class(...)

3. 用户写的 config 被 validate：
   类型错、字段错会在这里报错

4. 默认值被补齐：
   用户没写的字段用 pass 默认值

5. 搜索空间被拆开：
   固定值 vs SearchParameter

6. no-search 模式下生成最终 config object
```

所以 pass 的配置来源有三层：

```text
用户 workflow config
  覆盖
pass._default_config(accelerator_spec)
  再结合
search point / no-search setting
```

最终才变成：

```python
p.config
```

### 6.1 pass 参数在哪里定义

每个 pass 都要实现：

```python
@classmethod
def _default_config(cls, accelerator_spec):
    return {
        "param_name": PassConfigParam(...),
        ...
    }
```

例如 GPTQ 的参数在：

```text
olive/passes/pytorch/gptq.py
```

ModelBuilder 的参数在：

```text
olive/passes/onnx/model_builder.py
```

如果你想知道一个 pass 能配置什么，第一优先级不是 README，而是看这个 pass 的 `_default_config()`。

### 6.2 pass type 怎么找到 class

所有 concrete `Pass` 子类会自动注册：

```python
class Pass(ABC):
    registry: ClassVar[dict[str, type["Pass"]]] = {}

    def __init_subclass__(cls, **kwargs):
        if not inspect.isabstract(cls):
            cls.registry[cls.__name__.lower()] = cls
```

所以：

```text
"Gptq" -> Pass.registry["gptq"] -> Gptq class
"ModelBuilder" -> Pass.registry["modelbuilder"] -> ModelBuilder class
```

实际 import 还会经过 package config：

```python
pass_cls = self.olive_config.import_pass_module(pass_config.type)
```

这样 Olive 可以按 pass type 动态 import 对应模块。

## 7. Engine 怎样运行 pass

配置算完后，不做 search 的路径是：

```python
Engine._run_no_search()
  -> _compute_no_search_pass_configs()
  -> _run_passes()
```

`_run_passes()` 很直白：

```python
for pass_name in self.computed_passes_configs:
    model_config, model_id = self._run_pass(
        pass_name,
        model_config,
        model_id,
        accelerator_spec,
    )
```

也就是说，`passes` 在 config 里的顺序就是执行顺序。

### 7.1 单个 pass 的执行链

`_run_pass()` 是核心：

```python
pass_config = self.computed_passes_configs[pass_name]
pass_type_name = pass_config.type

pass_cls = self.olive_config.import_pass_module(pass_config.type)

if not pass_cls.validate_config(pass_config.config, accelerator_spec):
    return INVALID_CONFIG, None

p = pass_cls(accelerator_spec, pass_config.config, self.get_host_device())
pass_config = p.config.to_json()

output_model_id = self.cache.get_output_model_id(
    pass_type_name,
    pass_config,
    input_model_id,
    run_accel,
)

if cache hit:
    load model from cache
else:
    output_model_path = self.cache.get_model_cache_path(output_model_id)
    host = self.host_for_pass(pass_name)
    output_model_config = host.run_pass(p, input_model_config, output_model_path)
    cache model and run
```

这里有几个关键点。

### 7.2 Olive 先查 cache

cache key 由这些东西决定：

```text
pass type
pass final config
input model id
accelerator spec
```

所以如果你重复跑同样配置，Olive 可能直接：

```text
Loaded model from cache
```

这也是为什么学习时要看：

```text
.olive-cache/default_workflow/runs/<run_id>/run.json
```

它记录的是这次 pass 实际使用的 config。

### 7.3 host.run_pass() 才真正执行

`_run_pass()` 不直接调用 `p.run()`，而是：

```python
output_model_config = host.run_pass(p, input_model_config, output_model_path)
```

原因是 pass 可以在不同 system 上跑：

```text
LocalSystem
Docker
PythonEnvironment
target system
```

对本地运行来说，`LocalSystem.run_pass()` 最终会把 `ModelConfig` 变成 `ModelHandler`，然后调用：

```python
p.run(model_handler, output_model_path)
```

### 7.4 Pass.run() 再调 _run_for_config()

`Pass.run()` 在：

```text
olive/passes/olive_pass.py
```

核心：

```python
def run(self, model, output_model_path):
    if not self._initialized:
        self._initialize()

    output_model = self._run_for_config(model, self.config, output_model_path)

    output_model.model_attributes = output_model.model_attributes or model.model_attributes
    Pass._carry_forward_additional_files(model, output_model)
    return output_model
```

真正的算法在每个 pass 自己的：

```python
def _run_for_config(self, model, config, output_model_path):
    ...
```

所以阅读一个 pass 时，顺序是：

```text
_default_config()
  看能配置什么

validate_config()
  看哪些配置组合不允许

_initialize()
  看运行前初始化什么

_run_for_config()
  看真正做了什么
```

## 8. 你的 Qwen INT4 两个 pass

### 8.1 Gptq pass

源码：

```text
olive/passes/pytorch/gptq.py
```

作用：

```text
输入：HfModelHandler，指向 Qwen/Qwen2.5-0.5B-Instruct
输出：量化后的 HF/PyTorch 中间模型，通常是 safetensors
```

你的 cache 里类似：

```text
.olive-cache/default_workflow/runs/7a30fd35/
  run.json
  models/model.safetensors
```

GPTQ 不是简单“把 fp16 数字四舍五入成 4bit”。它会用校准数据估计权重量化误差，并在量化过程中补偿误差。

你需要知道的配置：

```text
bits: 4
group_size: 128 或你的 --block_size
sym: true
damp_percent: 0.01
```

如果你要改 GPTQ，通常改：

```json
"gptq": {
  "type": "Gptq",
  "config": {
    "bits": 4,
    "group_size": 64,
    "sym": true
  }
}
```

### 8.2 ModelBuilder pass

源码：

```text
olive/passes/onnx/model_builder.py
```

作用：

```text
输入：HF 模型目录或 GPTQ 后的中间模型
输出：ONNX Runtime GenAI package
```

它内部调用：

```python
from onnxruntime_genai.models.builder import create_model

create_model(
    model_name=model_path,
    input_path=input_path,
    output_dir=...,
    precision=precision,
    execution_provider=target_execution_provider,
    **extra_args,
)
```

所以最终 ONNX 图和 `genai_config.json` 的生成，主要由 `onnxruntime-genai` 完成。Olive 负责：

```text
准备输入模型
决定 precision / EP / extra options
调用 builder
缓存输出
把输出包装成 ONNXModelHandler
```

你需要知道的配置：

```text
precision: int4
int4_block_size: 32
int4_accuracy_level: 4
int4_op_types_to_quantize: ["MatMul", "Gather"]
```

如果你要改 ModelBuilder：

```json
"model_builder": {
  "type": "ModelBuilder",
  "config": {
    "precision": "int4",
    "int4_block_size": 64,
    "int4_accuracy_level": 4,
    "int4_op_types_to_quantize": ["MatMul"]
  }
}
```

## 9. 最终输出目录是什么

你的最终目录：

```text
models/qwen/
  model.onnx
  model.onnx.data
  genai_config.json
  config.json
  model_config.json
  tokenizer.json
  tokenizer_config.json
  chat_template.jinja
  generation_config.json
```

文件含义：

| 文件 | 作用 |
| --- | --- |
| `model.onnx` | ONNX graph，包含输入输出、节点、算子连接。 |
| `model.onnx.data` | 外部权重数据。大模型通常把权重放在外部 data 文件里。 |
| `genai_config.json` | ONNX Runtime GenAI 读取的生成式配置，包括 KV cache、search、输入输出名等。 |
| `config.json` | Hugging Face 模型结构配置。 |
| `model_config.json` | ORT GenAI/ModelBuilder 相关模型配置。 |
| `tokenizer.json` | tokenizer 词表和规则。 |
| `tokenizer_config.json` | tokenizer 附加设置。 |
| `chat_template.jinja` | 把 OpenAI messages 渲染成 Qwen prompt。 |
| `generation_config.json` | 默认生成参数。 |

`model.onnx` 和 `model.onnx.data` 必须放在一起。

## 10. 如果你想根据配置 configure pass

有两种方式。

### 10.1 方式 A：继续用 `olive optimize`

适合简单参数：

```bash
olive optimize \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --precision int4 \
  --block_size 64 \
  --output_path models/qwen-int4-block64 \
  --log_level 1
```

这个会让 optimize 自动生成 pass config。

优点：

```text
简单
不容易写错 workflow schema
适合快速试 precision / provider / block_size
```

缺点：

```text
只能改 CLI 暴露出来的选项
pass 顺序和启用逻辑由 optimize.py 决定
```

### 10.2 方式 B：写 workflow JSON/YAML

适合你想完全控制 pass。

最小例子：

```json
{
  "input_model": {
    "type": "HfModel",
    "config": {
      "model_path": "Qwen/Qwen2.5-0.5B-Instruct"
    }
  },
  "systems": {
    "local_system": {
      "type": "LocalSystem",
      "accelerators": [
        {
          "execution_providers": ["CPUExecutionProvider"]
        }
      ]
    }
  },
  "target": "local_system",
  "output_dir": "models/qwen-custom",
  "passes": {
    "gptq": {
      "type": "Gptq",
      "config": {
        "bits": 4,
        "group_size": 64,
        "sym": true
      }
    },
    "model_builder": {
      "type": "ModelBuilder",
      "config": {
        "precision": "int4",
        "int4_block_size": 64,
        "int4_accuracy_level": 4,
        "int4_op_types_to_quantize": ["MatMul", "Gather"]
      }
    }
  }
}
```

运行：

```bash
olive run --config qwen_custom.json
```

这里你需要知道：

```text
passes 的 key，例如 "gptq"，是 workflow 中的节点名。
type，例如 "Gptq"，是 pass class 名。
config，是传给这个 pass 的用户配置。
```

节点名可以自己取，但建议和 pass 类型接近：

```json
"my_gptq_experiment": {
  "type": "Gptq",
  "config": {...}
}
```

执行顺序由 `passes` 的顺序决定。

### 10.3 pass 配置字段从哪里查

不要猜。查 pass 的 `_default_config()`。

例如：

```bash
rg -n "def _default_config" olive/passes/pytorch/gptq.py
rg -n "def _default_config" olive/passes/onnx/model_builder.py
```

然后读：

```text
PassConfigParam(type_=..., default_value=..., required=..., description=...)
```

这就是可配置字段的来源。

## 11. 配置 pass 时要理解的字段

一个 pass 节点通常是：

```json
{
  "type": "SomePass",
  "config": {
    "param": "value"
  },
  "host": "optional_system_name",
  "evaluator": "optional_evaluator_name"
}
```

字段含义：

| 字段 | 意义 |
| --- | --- |
| `type` | pass class 名，Olive 用它找到具体 pass。 |
| `config` | 这个 pass 的参数。会经过 `generate_config()` 校验和补默认值。 |
| `host` | 这个 pass 在哪个 system 上跑。不写则用 engine host。 |
| `evaluator` | 这个 pass 后用哪个 evaluator。不写则用 engine evaluator。 |

### 11.1 `host` 和 `target` 区别

```text
host:
  pass 在哪里执行。

target:
  evaluation 或需要 target 执行的 pass 在哪里跑。
```

简单本地 CPU workflow 里，两者通常都是 local。

复杂场景：

```text
host = 本地机器，负责转换和量化
target = 设备或模拟环境，负责评测性能/精度
```

### 11.2 `accelerator_spec` 会影响 pass config

`Pass._default_config(accelerator_spec)` 可以根据 accelerator 返回不同默认值。

因此同一个 workflow 在 CPU/CUDA/QNN 下，最终 pass config 可能不同。

你要看最终结果，以 cache 里的 `run.json` 为准：

```text
.olive-cache/default_workflow/runs/<run_id>/run.json
```

## 12. search 模式和 no-search 模式

你当前是 no-search。

no-search：

```text
每个 pass 只取一个 config
顺序执行一次
```

调用链：

```text
Engine._run_no_search()
  -> _compute_no_search_pass_configs()
  -> _run_passes()
```

search：

```text
pass config 里可以有多个候选值
search_strategy 采样不同组合
每个组合跑一条 pass flow
根据 evaluator metric 选 Pareto frontier
```

调用链：

```text
Engine._run_search()
  -> _get_search_space_config()
  -> search_strategy.initialize()
  -> for sample in search_strategy
       _compute_search_pass_configs(sample)
       _run_passes()
       record_feedback_signal()
```

如果你只是想明确控制 GPTQ / ModelBuilder 参数，不需要 search。直接写固定 config。

## 13. 缓存如何影响你看到的结果

Olive 的 cache key 主要由：

```text
input model id
pass type
pass final config
accelerator spec
```

决定。

所以：

```text
同一个模型 + 同一个 pass + 同一个 config
  -> 复用 cache

改 group_size / block_size / precision / EP
  -> 生成新 cache run
```

查看实际 run：

```bash
cd /Users/gouguotao/nxp/Olive

find .olive-cache/default_workflow/runs -name run.json -maxdepth 3 -print
```

看每个 run：

```bash
cat .olive-cache/default_workflow/runs/<run_id>/run.json
```

如果你发现命令很快结束，可能是 cache hit，不代表重新量化了一遍。

## 14. 调试和学习时应该看哪些文件

### 14.1 看 workflow 最终配置

```bash
cat .olive-cache/default_workflow/olive_config.json
```

回答：

```text
input_model 是什么？
passes 顺序是什么？
每个 pass 用户配置是什么？
target/system 是什么？
output_dir 是什么？
```

### 14.2 看每个 pass 的真实配置

```bash
find .olive-cache/default_workflow/runs -name run.json -maxdepth 3 -print
```

回答：

```text
generate_config() 后最终参数是什么？
默认值补了什么？
accelerator 是什么？
input/output model id 是什么？
```

### 14.3 看 footprint

```bash
find .olive-cache/default_workflow -name '*footprint*.json' -print
```

回答：

```text
pass 链条如何连接？
哪个 model_id 是哪个 pass 的输出？
有没有 evaluation metrics？
```

### 14.4 看最终模型目录

```bash
du -sh models/qwen
ls -lh models/qwen
```

回答：

```text
最终产物是否生成？
ONNX external data 是否存在？
tokenizer 和 genai_config 是否齐全？
```

## 15. 如果你想新增或修改一个 pass

### 15.1 修改已有 pass 的配置

优先写 workflow config，不要直接改源码。

例子：只改 GPTQ group size：

```json
"passes": {
  "gptq": {
    "type": "Gptq",
    "config": {
      "bits": 4,
      "group_size": 32,
      "sym": true
    }
  },
  "model_builder": {
    "type": "ModelBuilder",
    "config": {
      "precision": "int4"
    }
  }
}
```

### 15.2 修改 `olive optimize` 自动生成的 pass

如果你想让 `olive optimize --some_new_arg` 自动影响 pass，需要改：

```text
olive/cli/optimize.py
```

通常要做三处：

```text
1. register_subcommand()
   添加 CLI 参数

2. _validate_arguments()
   检查参数组合是否合法

3. _get_xxx_pass_config()
   把 CLI 参数写进 pass config
```

例如新增一个 ModelBuilder 参数：

```python
sub_parser.add_argument("--my_mb_option", type=str)
```

然后：

```python
def _get_model_builder_pass_config(self):
    config = {"type": "ModelBuilder", "precision": precision.value}
    if self.args.my_mb_option:
        config["extra_options"]["my_mb_option"] = self.args.my_mb_option
    return config
```

### 15.3 新增一个 pass class

最小结构：

```python
from olive.passes.olive_pass import Pass
from olive.passes.pass_config import PassConfigParam


class MyPass(Pass):

    @classmethod
    def _default_config(cls, accelerator_spec):
        return {
            "my_param": PassConfigParam(
                type_=int,
                default_value=1,
                description="My parameter",
            )
        }

    @classmethod
    def validate_config(cls, config, accelerator_spec) -> bool:
        return config.my_param > 0

    def _run_for_config(self, model, config, output_model_path):
        # 读取 model
        # 生成新模型到 output_model_path
        # 返回新的 ModelHandler
        return output_model
```

然后确保 package config 能 import 到这个 pass 模块。否则 workflow 里写：

```json
"type": "MyPass"
```

但 Olive 找不到 class。

## 16. 你的 Qwen 场景推荐实验

### 16.1 改 block size

```bash
olive optimize \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --precision int4 \
  --block_size 64 \
  --output_path models/qwen-int4-block64 \
  --log_level 1
```

然后比较：

```bash
du -sh models/qwen models/qwen-int4-block64
```

再用 EvalScope 比较 accuracy 和 latency。

### 16.2 改 ModelBuilder 量化算子

写 workflow config，让：

```json
"int4_op_types_to_quantize": ["MatMul"]
```

和：

```json
"int4_op_types_to_quantize": ["MatMul", "Gather"]
```

分别生成模型，对比：

```text
文件大小
推理速度
EvalScope 分数
```

### 16.3 不要只看 parameter count

量化通常不会减少“参数个数”，而是减少“每个参数占的 bit 数”和可能改变算子表示。

所以更应该看：

```text
模型文件大小
内存占用
tokens/s
latency
EvalScope accuracy
```

对于你的模型，可以粗略理解：

```text
参数数量差不多仍是 Qwen2.5-0.5B 级别
存储从 fp16/bf16 的约 2 bytes/param 变成 int4 约 0.5 bytes/param，加上 scale/zero point/metadata
```

## 17. 最重要的源码阅读顺序

如果你要理解整个链条，按这个顺序读：

1. `olive/cli/optimize.py`
   看 `olive optimize` 如何决定 pass 链。

2. `olive/workflows/run/config.py`
   看 workflow schema，尤其 `RunConfig`、`RunPassConfig`、`RunEngineConfig`。

3. `olive/workflows/run/run.py`
   看 `RunConfig` 如何创建 `Engine`，如何创建 accelerator。

4. `olive/engine/engine.py`
   看 `_compute_no_search_pass_configs()` 和 `_run_pass()`。

5. `olive/passes/olive_pass.py`
   看 pass 配置如何生成，pass 如何运行。

6. `olive/passes/pytorch/gptq.py`
   看 GPTQ pass 的参数和实际量化逻辑。

7. `olive/passes/onnx/model_builder.py`
   看 ModelBuilder 如何调用 `onnxruntime-genai`。

只要你理解这条链：

```text
CLI args / JSON config
  -> RunConfig
  -> Engine.input_passes_configs
  -> Pass.generate_config()
  -> Engine.computed_passes_configs
  -> Engine._run_pass()
  -> host.run_pass()
  -> Pass.run()
  -> pass._run_for_config()
  -> output ModelHandler
```

就能看懂 Olive 的大部分 workflow 行为。
