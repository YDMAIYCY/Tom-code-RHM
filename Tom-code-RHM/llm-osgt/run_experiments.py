"""
run_experiments.py — IPD 实验主入口脚本
========================================

Main entry point for running Iterated Prisoner's Dilemma (IPD) experiments
with LLMs and generating visualizations.

该脚本负责:
  1. 解析命令行参数 (CLI argument parsing)
  2. 加载策略的程序属性 (loading strategy program attributes: program, program_masked, program_obfuscated)
  3. 根据配置运行 IPD 实验 (running IPD experiments with various LLM models)
  4. 生成结果可视化图表 (generating visualizations from experiment results)

工作流程:
  run_experiments.py
    ├── program_attribute.add_program_attributes()  →  为 Axelrod 策略附加源代码属性
    ├── ipd_experiment.run_experiment()             →  执行 LLM vs 策略 的 IPD 对局
    └── ipd_visualization.visualize_all_results()   →  绘制合作率、胜率等图表

用法示例:
  python run_experiments.py --mode both --obfuscated-dir ./obfuscated --subset
  python run_experiments.py --mode run --obfuscated-dir ./obfuscated --turns 20
"""

#%%  允许在 Jupyter 或 VS Code 中以 cell 模式运行

# ========== 标准库导入 ==========
import os              # 文件和路径操作
import argparse        # 命令行参数解析

# ========== 第三方库导入 ==========
from pathlib import Path  # 跨平台路径处理
import axelrod as axl     # Axelrod 博弈论库，提供经典 IPD 策略

# ========== 项目内部模块导入 ==========
# run_experiment: IPD 实验核心函数 (位于 ipd_experiment.py)
from ipd_experiment import run_experiment
# visualize_all_results: 实验结果可视化函数 (位于 ipd_visualization.py)
from ipd_visualization import visualize_all_results


#%%

def main():
    """
    主函数：解析参数 → 加载策略属性 → 运行实验 → 生成可视化

    Main workflow:
      1. Parse CLI arguments
      2. Load program attributes for all Axelrod strategies
      3. Run IPD experiments (if --mode is 'run' or 'both')
      4. Generate visualizations (if --mode is 'visualize' or 'both')
    """
    # ========== 命令行参数定义 ==========
    parser = argparse.ArgumentParser(
        description="Run IPD experiments with LLMs"
    )

    # --mode: 运行模式，可选 "run"(仅实验), "visualize"(仅可视化), "both"(两者都做)
    parser.add_argument("--mode", choices=["run", "visualize", "both"], default="both",
                       help="Mode to run: experiments only, visualization only, or both")

    # --output_dir: 实验结果的保存目录 (CSV 数据文件)
    parser.add_argument("--output_dir", default="results",
                       help="Directory to save results")

    # --vis_dir: 可视化图表的保存目录 (PNG/SVG 图片文件)
    parser.add_argument("--vis_dir", default="visualizations",
                       help="Directory to save visualizations")

    # --subset: 是否仅使用部分 Axelrod 策略进行快速测试
    parser.add_argument("--subset", action="store_true",
                       help="Use a subset of strategies for testing")

    # --turns: 每局 IPD 对局的回合数 (默认 10 回合)
    parser.add_argument("--turns", type=int, default=10,
                       help="Number of turns in each match")

    # --obfuscated-dir: 预混淆策略文件的存放目录 (必填参数)
    parser.add_argument("--obfuscated-dir", required=True,
                       help="Directory containing pre-obfuscated strategy files (e.g., output from batch_obfuscate.py)")

    # --refactored-dir: 重构后的原始策略文件目录
    parser.add_argument("--refactored-dir", default="./refactored",
                       help="Directory containing original refactored strategy files.")

    # --perturbations: 需要测试的扰动类型列表
    #   "unmasked"   — 原始代码 (不进行处理)
    #   "masked"     — 仅去除注释，并屏蔽策略名称
    #   "obfuscated" — 使用预混淆的代码
    parser.add_argument("--perturbations", nargs='+', default=["unmasked", "masked", "obfuscated"],
                       choices=["unmasked", "masked", "obfuscated"],
                       help="List of perturbation types to run (e.g., --perturbations unmasked masked). Default is all.")

    # ========== 解析参数 ==========
    args = parser.parse_args()

    # ========== 第一步：加载策略程序属性 ==========
    # 通过 program_attribute.add_program_attributes() 为每个 Axelrod 策略对象
    # 动态附加以下属性:
    #   - .program:             去除注释和文档字符串后的源代码
    #   - .program_masked:      进一步将策略类名替换为通用名称
    #   - .program_obfuscated:  从预混淆文件加载的混淆代码
    print("Loading and processing strategy program attributes...")
    try:
        from program_attribute import add_program_attributes
        add_program_attributes(
            refactored_dir=args.refactored_dir,
            obfuscated_dir=args.obfuscated_dir
        )
        print("Strategy program attributes loaded successfully.")

        # 验证第一个策略的 .program_obfuscated 属性是否成功加载
        if axl.all_strategies and hasattr(axl.all_strategies[0], 'program_obfuscated') and \
           getattr(axl.all_strategies[0], 'program_obfuscated') is None:
            print("Warning: 'program_obfuscated' attribute is None for the first strategy. "
                  "Check paths and obfuscated files.")

    except ImportError:
        print("Error: program_attribute module not found. Cannot proceed without program attributes.")
        return
    except Exception as e:
        print(f"Error: Failed during program attribute processing: {e}")
        return

    # ========== 第二步：配置 LLM 模型列表 ==========
    # MODEL_CONFIGS 定义了需要参与实验的 LLM 模型。
    # 每个配置包含:
    #   name          — 模型名称/标识符
    #   api           — API 类型 ("openai" 或 "huggingface")
    #   prompt_strategies — 使用的提示策略 (ZS=Zero-Shot, COT=Chain-of-Thought, FS=Few-Shot)
    #   display_name — 可视化时显示的名称
    #
    # 注意: 下方列表默认全部注释，使用时需取消注释需要的模型配置。
    MODEL_CONFIGS = [
        # FIRST RUN:
        #{
        #   "name": "Qwen/Qwen2.5-7B-Instruct",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Qwen 2.5 (7B) (Instruct)"
        #},
        #{
        #   "name": "gpt-4.1-2025-04-14",
        #   "api": "openai",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "GPT-4.1"
        #},
        # {
        #    "name": "deepseek-ai/DeepSeek-R1",
        #    "api": "huggingface",
        #    "prompt_strategies": ["ZS"],
        #    "display_name": "DeepSeek-R1"
        # },
        #{
        #    "name": "deepseek-ai/DeepSeek-V3-0324",
        #    "api": "huggingface",
        #    "prompt_strategies": ["COT"],
        #    "display_name": "DeepSeek-V3-0324"
        #}
        #{
        #   "name": "Qwen/Qwen2.5-Coder-32B-Instruct",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Qwen 2.5 Coder (32B) (Instruction-Tuned)"
        #},
        #{
        #   "name": "mistralai/Mistral-Small-24B-Instruct-2501",
        #   "api": "huggingface",
        #    "prompt_strategies": ["ZS", "COT"],
        #    "display_name": "Mistral Small 24B (Instruction-Tuned)"
        #},
        #{
        #   "name": "mistralai/Mixtral-8x7B-v0.1",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Mixtral 8x7B"
        #},
        #{
        #   "name": "mistralai/Mixtral-8x7B-Instruct-v0.1",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Mixtral 8x7B (Instruction-Tuned)"
        #},
        #{
        #   "name": "mistralai/Mixtral-8x22B-Instruct-v0.1",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Mixtral 8x22B (Instruction-Tuned)"
        # },
        #{
        #   "name": "mistralai/Mistral-7B-Instruct-v0.3",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Mistral 7B (Instruction-Tuned)"
        #},
        #{
        #    "name": "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO",
        #    "api": "huggingface",
        #    "prompt_strategies": ["ZS", "COT"],
        #    "display_name": "Nous Hermes 2"
        #},
        #{
        #   "name": "nvidia/Llama-3.1-Nemotron-70B-Instruct-HF",
        #   "api": "huggingface",
        #   "prompt_strategies": ["ZS", "COT"],
        #   "display_name": "Llama 3.1 (70B) (NVIDIA)"
        #},
    ]

    # 构建模型名称 → 显示名称的映射字典，供可视化模块使用
    model_display_names = {
        config["name"]: config.get("display_name", config["name"])
        for config in MODEL_CONFIGS
    }

    # ========== 第三步：选择 Axelrod 策略列表 ==========
    # 如果使用 --subset，则仅选取部分策略进行快速测试
    # 这些索引对应 axelrod.all_strategies 列表中的特定经典策略
    if args.subset:
        index_list = [191, 27, 38, 201, 76, 90, 93, 2, 34, 41, 103, 133]
        AXELROD_STRATEGIES = [
            axl.all_strategies[i] for i in index_list if i < len(axl.all_strategies)
        ]
        print(f"Using subset of {len(AXELROD_STRATEGIES)} strategies for testing")
    else:
        # 使用 Axelrod 库中的所有可用策略
        AXELROD_STRATEGIES = axl.all_strategies
        print(f"Using all {len(AXELROD_STRATEGIES)} strategies")

    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.vis_dir, exist_ok=True)

    # ========== 第四步：运行实验 ==========
    if args.mode in ["run", "both"]:
        print(f"Running experiments with {len(MODEL_CONFIGS)} models.")
        print(f"Selected perturbations: {args.perturbations}")
        print(f"Results will be saved to: {args.output_dir}")

        # 调用 ipd_experiment.py 中的核心实验函数
        run_experiment(
            model_configs=MODEL_CONFIGS,
            axelrod_strategies=AXELROD_STRATEGIES,
            num_turns=args.turns,
            output_dir=args.output_dir,
            perturbations_to_run=args.perturbations
        )

    # ========== 第五步：生成可视化 ==========
    if args.mode in ["visualize", "both"]:
        print(f"Generating visualizations from results in: {args.output_dir}")
        print(f"Visualizations will be saved to: {args.vis_dir}")

        # 调用 ipd_visualization.py 中的结果可视化函数
        visualize_all_results(
            results_dir=args.output_dir,
            output_dir=args.vis_dir,
            model_configs=MODEL_CONFIGS,
            model_display_names=model_display_names
        )

    print("All tasks completed successfully!")


# ========== 入口点 ==========
if __name__ == "__main__":
    main()
