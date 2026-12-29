# OptiX Plugin Developer Guide

## 1. Overview

OptiX supports custom plugins. You can develop your own plugins to customize parameter search configuration, service frameworks, and performance benchmark tools.

## 2. Applicable Users and Prerequisites

This document applies to developers who need to extend the OptiX optimization capabilities. Before you start, confirm the following:

- You have installed msModeling and OptiX, and `msmodeling optix -h` runs properly.
- You are familiar with Python package structures, `pyproject.toml`, and the entry points mechanism.
- You have identified what needs to be extended: search parameter configuration, service frameworks, or performance benchmark tools.

> [!NOTE]
> If the plugin starts the deployment stack by creating a `subprocess` on its own, use `optix.deploy_env.build_deploy_env` to build the subprocess environment instead of passing `os.environ` directly. If the first element of the command is an executable name, call `materialize_command(self.command, self.env, ctx)` to resolve it to an absolute path before starting the subprocess. For the API description, see [`optix/deploy_env.py`](../../../optix/deploy_env.py).
> [!NOTE]
> In the following examples, the `optix.*` module paths depend on the installed OptiX version. If the current repository branch does not contain the OptiX source code, switch to a release branch that contains the OptiX code or install the corresponding release package.

The process of developing a custom plugin is as follows:

1. Create a Python project as a plugin.
2. Develop the custom plugin.

## 3. Plugin Integration Process Overview

| Step | Objective | Key Operation |
| --- | --- | --- |
| 1 | Create the plugin project. | Create an independent Python project and prepare `pyproject.toml`. |
| 2 | Implement extension classes. | Inherit from `Settings`, `SimulatorInterface`, or `BenchmarkInterface` as needed. |
| 3 | Register the extension. | Implement `register()` in the plugin package and call the OptiX registration function. |
| 4 | Declare the entry point. | Add `[project.entry-points.'optix.plugins']` to `pyproject.toml`. |
| 5 | Install and verify. | Run `pip install -e .` and confirm that the extension is loaded by running `msmodeling optix -h`. |

## 4. Procedure for Developing the Custom Plugin

### 4.1 Customizing Search Parameters

1. Inherit from the `Settings` class.

    `settings` is implemented through `pydantic-settings`. You can customize the class by adding or removing attributes. Example:

    ```python
    from optix.config.config import Settings
    class CusSettings(Settings):
        name: str = "vllm-inference-optimization"
    ```

2. Register the `settings` with its initialization function.

    Add a registration function to your Python project to register your `Settings` class with its initialization method. Example:

    ```python
    def register():
        from vllm_inference_optimization.settings import CusSettings
        from optix.config.config import register_settings
        register_settings(lambda : CusSettings())
    ```

3. Use the `settings`.

    Import `get_settings` to retrieve your custom `settings`. Example:

    ```python
    from optix.config.config import get_settings
    settings = get_settings()
    ```

### 4.2 Customizing a Service Framework

1. Inherit from `optix.optimizer.simulator.SimulatorInterface`, and implement the `base_url` and `data_field` properties and the `update_command` method. Example:

    ```python
    class optix.optimizer.simulator.SimulatorInterface()
        Bases: ABC
        # Operate the service framework. Handles service-related operations
        abstract property data_field: Tuple[OptimizerConfigField] | None
            # Get the data_field property 
            Returns: Optional[Tuple[OptimizerConfigField]]
        abstract property setter data_field: Tuple[OptimizerConfigField] | None
            # Set the data_field property 
            Returns: None
        abstract update_command() → None
            # Update the startup command from data_field before service startup. Updates the self.command property
            Returns: None
        update_config(params: Tuple[OptimizerConfigField] | None = None) → bool
            # Update the service configuration file or other configurations from the parameters. Before service startup, modify the configuration file based on the passed parameter values to make the new configuration take effect
            Args:
                #params: tuning parameter list, a tuple defined by the value and config_position of each element
            Returns: bool, indicating whether the update succeeded or failed
        abstract stop()
            # Other preparation work at runtime 
            Returns: None
    ```

2. Register the service framework in the `__init__.py` file. Example:

    ```python
    from optix.optimizer.register import register_simulator
    register_simulator("vllm_infer", VllmSimulator)
    ```

    If the plugin depends on an executable in `PATH`, such as `vllm`, declare `required_executable = "vllm"` on the implementation class. The framework automatically validates it before constructing the plugin for `-e`. You do not need to write `shutil.which` in the plugin. Engines that use a fixed installation path, such as MindIE, can omit this attribute.

### 4.3 Customizing a Performance Benchmark Tool

1. Inherit from `optix.optimizer.benchmark.BenchmarkInterface`, and implement the `data_field` property and the `get_performance_index` method.
Example:

    ```python
    class optix.optimizer.benchmark.BenchmarkInterface():
        Bases: ABC
        property num_prompts: Tuple[OptimizerConfigField] | None
            # Get the number of data requests
            Returns: Optional[Tuple[OptimizerConfigField]]
            
        property setter num_prompts: Tuple[OptimizerConfigField] | None
            # Set the number of data requests
            Returns: None
            
        property data_field: Tuple[OptimizerConfigField] | None
            # Get the data_field property 
            Returns: Optional[Tuple[OptimizerConfigField]]
            
        abstract property setter data_field: Tuple[OptimizerConfigField] | None
            # Set the data_field property 
            Returns: None
        
        abstract get_performance_index() → PerformanceIndex
            # Get the performance metrics 
            #Returns: metrics data class
        
        abstract stop()
            # Other preparation work at runtime 
            Returns: None
        
        abstract update_command() → None
            # Update the startup command from data_field before service startup. Updates the self.command property 
            Returns: None
    ```

2. Register the benchmark tool in the `__init__.py` file. Example:

    ```python
    from optix.optimizer.register import register_benchmarks
    register_benchmarks("vllm_infer_benchmark", VllmBenchMark)
    ```

    If the benchmark tool depends on a CLI in `PATH`, declare `required_executable = "your_tool"` on the implementation class. The framework automatically validates it before constructing the plugin for `-b`.

3. Set the plugin entry point.

    Add your custom registration function to the entry point group 'optix.plugins'.
    Register it by calling the `register` function from the `vllm_inference_optimization` module. For example:

    ```toml
    [project.entry-points.'optix.plugins']
    vllm_inference_optimization = "vllm_inference_optimization:register"
    ```

4. Install the plugin.
    Set the entry point to `optix.plugins`. Example:

    ```toml
    [project.entry-points.'optix.plugins']
    vllm_inference_optimization="vllm_inference_optimization:register"
    ```

    Before using the plugin mode, install the plugin in the plugin directory (ensure that the current path contains `pyproject.toml`). For example:

    ```bash
    pip install -e .
    ```

5. Use the plugin.

    You can specify which plugin modules to use via the OptiX CLI arguments.
    For example, after registering the service framework `vllm_infer` and the benchmark tool `vllm_infer_benchmark`, check whether they appear in the supported services and benchmark tools.

    ```bash
    msmodeling optix -h
    ```

    ```text
    options:
    -h, --help            show this help message and exit
    --load-breakpoint     Continue from where the last optimization was aborted.
    --backup              Back up optimizer data.
    -e {vllm,vllm_infer}, --engine {vllm,vllm_infer}
                          Engine used for model evaluation.
    -b {vllm_benchmark,vllm_infer_benchmark,ais_bench}, --benchmark-policy {vllm_benchmark,vllm_infer_benchmark,ais_bench}
                          Benchmark used for custom performance indicators.
    ```

    Run optimization using the specified plugin module:

    ```bash
    msmodeling optix -e vllm_infer -b vllm_infer_benchmark
    ```

## 5. P/D Service Parameter Search Plugin Extension Point

The built-in `--mode pd_disagg` still uses the existing `register_simulator()` and `register_benchmarks()` registration entry points. A P/D phase plugin can optionally implement the following:

```python
def configure_pd_phase(self, *, phase_name, phase_config):
    """Refresh the command or traffic semantics based on the prefill/decode phase."""
```

A Prefill benchmark plugin must set the output length to 1 token in the Prefill phase so that the request ends after the first token, minimizing the effect of the Decode
process on the measurement. The parameter name is determined by the specific benchmark. For example, pass the equivalent `output_len=1` through its own command configuration. Both P/D phase plugins must return the request throughput as a positive `throughput` value in req/s. The core orchestrator uses this value directly as the QPS of each phase and does not fall back to formulas based on TTFT, TPOT, or the concurrency level.

`pd_disagg` calls this extension point only to search for Prefill and Decode service parameters and recommend a ratio. After you start the complete PD service, use the regular
`standard` mode to set `skip_pso=true` and `manage_simulator_lifecycle=false` to adjust the benchmark-side concurrency and request rate.
This step does not call the PD simulator plugin. The TTFT/TPOT values output by the plugin must be in seconds, and throughput must be in req/s.
