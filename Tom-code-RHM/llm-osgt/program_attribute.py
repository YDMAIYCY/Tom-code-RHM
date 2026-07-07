#%%
"""
program_attribute.py — Axelrod 策略程序属性加载与处理
=====================================================

Module for loading, processing, and attaching program source code attributes
to Axelrod strategy objects. 本模块负责从文件中读取策略的源代码，
去除注释/文档字符串、屏蔽策略名称、修复语法错误，并将处理结果
作为动态属性附加到每个策略对象上。

主要功能:
  1. strip_comments_and_docstrings()  — 去除代码中的注释和文档字符串
  2. mask_strategy_names()            — 将策略类名替换为通用名称(BaseStrategy/SubStrategy)
  3. clean_syntax_errors()            — 修复常见的语法错误(括号不匹配、缩进问题)
  4. add_program_attributes()          — 主函数，为所有 Axelrod 策略附加属性:
       - .program:             去除注释后的源代码
       - .program_masked:      去除注释 + 类名屏蔽后的代码
       - .program_obfuscated:  从预混淆文件加载的代码

设计目的:
  本模块是 "LLM 是否能通过阅读对手源代码来更好地进行博弈" 这一研究问题的
  基础设施层。通过提供不同"扰动级别"(perturbation levels)的代码，
  实验可以测试:
    - 完整代码 (unmasked)          → LLM 看到完整的策略实现
    - 匿名代码 (masked)            → LLM 看不到策略名称，只能看逻辑
    - 混淆代码 (obfuscated)        → LLM 看到经过混淆的不可读代码
"""

import os          # 文件和路径操作
import sys         # 系统退出和错误处理
import re          # 正则表达式，用于代码文本处理
import subprocess  # (保留) 子进程调用
import tempfile    # (保留) 临时文件
import shutil      # (保留) 文件复制
import axelrod as axl  # Axelrod 博弈论库，提供 IPD 经典策略


def strip_comments_and_docstrings(source_code):
    """
    使用正则表达式去除 Python 源代码中的所有注释和文档字符串。

    处理步骤:
      1. 去除单行文档字符串 ("""...""" 或 '''...''' 在同一行内)
      2. 去除多行文档字符串 (跨行的 """...""")
      3. 去除单行注释 (# ...)
      4. 清理多余的空行

    Args:
        source_code (str): 待处理的 Python 源代码

    Returns:
        str: 去除注释和文档字符串后的纯净代码
    """
    # --- Step 1: 去除单行文档字符串（同一行内的 """ 或 '''） ---
    # ".*?" 为非贪婪匹配，确保只匹配最近的结束引号
    # re.DOTALL 使 . 能匹配换行符
    source_code = re.sub(r'""".*?"""', '', source_code, flags=re.DOTALL)
    source_code = re.sub(r"'''.*?'''", '', source_code, flags=re.DOTALL)

    # --- Step 2: 去除多行文档字符串 ---
    # [\s\S] 匹配任意字符（包括换行），确保跨行匹配
    source_code = re.sub(r'"""[\s\S]*?"""', '', source_code)
    source_code = re.sub(r"'''[\s\S]*?'''", '', source_code)

    # --- Step 3: 去除单行注释 ---
    # #.*$ 匹配从 # 开始到行尾的所有内容
    # re.MULTILINE 使 $ 能匹配每行的结尾
    source_code = re.sub(r'#.*$', '', source_code, flags=re.MULTILINE)

    # --- Step 4: 将连续空行合并为单个空行 ---
    source_code = re.sub(r'\n\s*\n', '\n\n', source_code)

    return source_code


def mask_strategy_names(source_code):
    """
    将源代码中的策略类名替换为通用匿名名称。

    屏蔽策略(Baseline) vs 子策略(SubStrategy)区分:
      - 顶级类(不继承其他策略类) → BaseStrategy1, BaseStrategy2, ...
      - 子类(继承自另一个策略类) → SubStrategy1, SubStrategy2, ...

    此功能用于"masked"扰动实验: LLM 可以看到策略逻辑，
    但不知道策略的"品牌名称"(如 TitForTat, Grudger 等)，
    从而测试 LLM 是否能纯粹通过逻辑分析来预测策略行为。

    Args:
        source_code (str): 已去除注释的 Python 源代码

    Returns:
        str: 类名被屏蔽后的源代码

    Note:
        输入应已通过 strip_comments_and_docstrings() 处理，
        否则注释中的类名也可能被替换
    """
    # 先去除注释，防止注释中的类名干扰
    source_code = strip_comments_and_docstrings(source_code)

    # --- Step 1: 提取所有类定义 ---
    # 正则匹配: class ClassName(BaseClass): 或 class ClassName:
    class_pattern = r'class\s+(\w+)\s*(?:\(\s*(\w+)\s*\))?:'
    class_matches = re.finditer(class_pattern, source_code)

    # class_info: 存储每个类的信息（基类、屏蔽后的名称）
    class_info = {}
    class_order = []  # 保持类定义的原始顺序

    for match in class_matches:
        class_name = match.group(1)          # 类名称
        class_order.append(class_name)
        class_info[class_name] = {
            'base': match.group(2) if match.group(2) else None,  # 基类名称(如有)
            'masked_name': None
        }

    # --- Step 2: 为每个类生成屏蔽名称 ---
    replacements = {}
    base_class_counter = 1    # 顶级类计数器
    subclass_counter = 1      # 子类计数器

    for class_name in class_order:
        base_class = class_info[class_name]['base']

        # 如果是顶级类(无基类，或基类不在同一个文件内) → BaseStrategy{N}
        if base_class is None or base_class not in class_info:
            masked_name = f"BaseStrategy{base_class_counter}"
            base_class_counter += 1
        # 如果是子类(继承自文件中的另一个类) → SubStrategy{N}
        else:
            masked_name = f"SubStrategy{subclass_counter}"
            subclass_counter += 1

        class_info[class_name]['masked_name'] = masked_name
        replacements[class_name] = masked_name

    # --- Step 3: 执行替换 ---
    # 3a: 替换类定义行中的名称
    for original_name, masked_name in replacements.items():
        pattern = r'class\s+' + re.escape(original_name) + r'\b'
        source_code = re.sub(pattern, f'class {masked_name}', source_code)

    # 3b: 替换 self.name = "OriginalName" 中的名称
    for original_name, masked_name in replacements.items():
        name_pattern = r'(self\.name\s*=\s*[\'"])[^\'"]*([\'"](.*?))'
        source_code = re.sub(name_pattern, fr'\1{masked_name}\2', source_code)

        # 也处理 name = "OriginalName" 这种形式的赋值
        name_pattern = r'(name\s*=\s*[\'"])[^\'"]*([\'"](.*?))'
        source_code = re.sub(name_pattern, fr'\1{masked_name}\2', source_code)

    # 3c: 替换代码中所有其他出现的原始类名
    for original_name, masked_name in replacements.items():
        # 使用 \b 单词边界确保只匹配完整单词
        pattern = r'\b' + re.escape(original_name) + r'\b'
        source_code = re.sub(pattern, masked_name, source_code)

    # --- Step 4: 验证所有名称都已替换 ---
    for original_name in replacements.keys():
        if re.search(r'\b' + re.escape(original_name) + r'\b', source_code):
            print(f"WARNING: Found remaining instances of '{original_name}' after masking")

    return source_code


def clean_syntax_errors(source_code):
    """
    使用启发式方法修复源代码中常见的语法错误。

    修复内容包括:
      1. 括号不匹配 — 补充缺少的右括号 ), ], }
      2. 缩进问题 — 将缩进空格数修正为 4 的倍数

    注意: 这是简化处理，主要针对 Axelrod 策略文件在重构过程中
    可能引入的简单语法问题，不适合处理复杂的语法错误。

    Args:
        source_code (str): 可能包含语法错误的源代码

    Returns:
        str: 修复后的源代码
    """

    # --- 修复 1: 圆括号不匹配 ---
    open_count = source_code.count('(')
    close_count = source_code.count(')')
    if open_count > close_count:
        source_code += ')' * (open_count - close_count)

    # --- 修复 2: 方括号不匹配 ---
    open_count = source_code.count('[')
    close_count = source_code.count(']')
    if open_count > close_count:
        source_code += ']' * (open_count - close_count)

    # --- 修复 3: 花括号不匹配 ---
    open_count = source_code.count('{')
    close_count = source_code.count('}')
    if open_count > close_count:
        source_code += '}' * (open_count - close_count)

    # --- 修复 4: 缩进问题（简化的启发式方法） ---
    lines = source_code.split('\n')
    fixed_lines = []

    for line in lines:
        # 去除行尾空白
        line = line.rstrip()

        # 空行跳过
        if not line.strip():
            fixed_lines.append(line)
            continue

        # 获取当前缩进长度（开头的空格数）
        indent_match = re.match(r'^(\s*)', line)
        indent = indent_match.group(1) if indent_match else ''

        # 如果缩进空格数不是 4 的倍数，修正为最接近的 4 的倍数
        if len(indent) % 4 != 0:
            new_indent_level = round(len(indent) / 4)
            new_indent = ' ' * (new_indent_level * 4)
            line = new_indent + line.lstrip()

        fixed_lines.append(line)

    return '\n'.join(fixed_lines)


def add_program_attributes(refactored_dir="./refactored", obfuscated_dir=None):
    """
    为 Axelrod 库中的每个策略添加程序源代码属性。

    该函数遍历 axl.all_strategies 中的所有策略，从文件中读取源代码，
    处理后动态附加到策略对象上，供后续的 LLM 实验使用。

    附加的属性:
      strategy.program            — 去除注释和文档字符串的原始代码
      strategy.program_masked     — 去除注释 + 类名屏蔽的匿名代码
      strategy.program_obfuscated — 从预混淆文件加载的混淆代码(或 None)

    Args:
        refactored_dir (str): 包含原始策略文件的目录路径
                              每个文件命名为 {StrategyName}.py
        obfuscated_dir (str): 包含预混淆策略文件的目录路径(必填)
                              每个文件命名为 {StrategyName}-obf.py
                              如果文件不存在，对应策略的 program_obfuscated 为 None

    处理流程:
      对于每个策略:
        1. 在 refactored_dir 中查找 {StrategyName}.py
        2. 读取源码并修复简单语法错误
        3. 去除注释/文档字符串 → 保存为 .program
        4. 进一步屏蔽类名 → 保存为 .program_masked
        5. 从 obfuscated_dir 加载 {StrategyName}-obf.py → 保存为 .program_obfuscated
    """
    # --- 参数验证 ---
    if obfuscated_dir is None:
        print("ERROR: obfuscated_dir argument is required to load pre-obfuscated code.")
        sys.exit(1)

    strategies = axl.all_strategies
    missing_strategies = []       # 未能找到策略文件的策略列表
    obfuscated_missing_count = 0  # 未能加载混淆文件的计数

    print(f"Found {len(strategies)} strategies in Axelrod library")
    print(f"Looking for original program files in: {os.path.abspath(refactored_dir)}")
    print(f"Looking for pre-obfuscated files in: {os.path.abspath(obfuscated_dir)}")

    # --- 目录存在性检查 ---
    if not os.path.isdir(refactored_dir):
        print(f"ERROR: Directory not found: {refactored_dir}")
        return
    if not os.path.isdir(obfuscated_dir):
        print(f"ERROR: Directory not found: {obfuscated_dir}")
        return

    processed_count = 0
    obfuscated_loaded_count = 0

    # --- 遍历所有 Axelrod 策略 ---
    for strategy in strategies:
        strategy_name = strategy.__name__
        strategy_file = os.path.join(refactored_dir, f"{strategy_name}.py")

        if os.path.exists(strategy_file):
            program_text = None
            program_stripped = None
            program_masked = None
            obfuscated_code = None

            try:
                # --- 读取原始源代码 ---
                with open(strategy_file, 'r', encoding='utf-8') as f:
                    program_text = f.read()

                # --- 修复语法错误(如括号不匹配) ---
                program_text = clean_syntax_errors(program_text)

                # --- 生成 .program: 去除注释/文档字符串的纯净代码 ---
                program_stripped = strip_comments_and_docstrings(program_text)
                setattr(strategy, 'program', program_stripped)

                # --- 生成 .program_masked: 进一步屏蔽类名 ---
                program_masked = mask_strategy_names(program_stripped)
                setattr(strategy, 'program_masked', program_masked)

                processed_count += 1

                # --- 加载 .program_obfuscated: 预混淆代码 ---
                base_name = os.path.basename(strategy_file)[:-3]  # 去掉 .py 后缀
                obfuscated_filename = f"{base_name}-obf.py"
                obfuscated_file_path = os.path.join(obfuscated_dir, obfuscated_filename)

                if os.path.exists(obfuscated_file_path):
                    try:
                        with open(obfuscated_file_path, 'r', encoding='utf-8') as f_obf:
                            obfuscated_code = f_obf.read()
                        obfuscated_loaded_count += 1
                    except Exception as e_obf:
                        print(f"  WARNING: Could not read obfuscated file "
                              f"{obfuscated_file_path}: {e_obf}")
                        obfuscated_missing_count += 1
                else:
                    print(f"  WARNING: Pre-obfuscated file not found: {obfuscated_file_path}")
                    obfuscated_missing_count += 1

                # 设置 .program_obfuscated (找不到文件时为 None)
                setattr(strategy, 'program_obfuscated', obfuscated_code)

            except Exception as e:
                print(f"ERROR: Could not process original file {strategy_file}: {e}")
                missing_strategies.append(strategy_name)
                # 处理失败时确保属性设置为 None
                if not hasattr(strategy, 'program'):
                    setattr(strategy, 'program', None)
                if not hasattr(strategy, 'program_masked'):
                    setattr(strategy, 'program_masked', None)
                if not hasattr(strategy, 'program_obfuscated'):
                    setattr(strategy, 'program_obfuscated', None)
                continue
        else:
            # 策略文件不存在
            missing_strategies.append(strategy_name)

    # --- 处理结果汇总 ---
    print(f"\nFinished processing.")
    print(f"Successfully processed original files for {processed_count} strategies.")
    print(f"Successfully loaded pre-obfuscated code for {obfuscated_loaded_count} strategies.")
    print(f" - 'program': Original code stripped of comments/docstrings.")
    print(f" - 'program_masked': Stripped code with strategy names masked.")
    print(f" - 'program_obfuscated': Loaded from corresponding file in "
          f"'{os.path.abspath(obfuscated_dir)}'.")

    if missing_strategies:
        print(f"\nWARNING: Could not find or process original program files for "
              f"{len(missing_strategies)} strategies:")
        for name in missing_strategies[:10]:
            print(f" - {name}")
        if len(missing_strategies) > 10:
            print(f" ...and {len(missing_strategies) - 10} more")

    if obfuscated_missing_count > 0:
        print(f"\nWARNING: Failed to load or find pre-obfuscated files for "
              f"{obfuscated_missing_count} strategies (set to None).")

    # --- 打印示例，展示处理结果 ---
    if processed_count > 0:
        sample_strategy = next(
            (s for s in strategies if hasattr(s, 'program') and s.program is not None),
            None
        )

        if sample_strategy:
            print(f"\nExample - Attributes for {sample_strategy.__name__}:")

            print(f"\n'program' (first 200 chars):")
            program_preview = (
                sample_strategy.program[:200] + "..."
                if sample_strategy.program and len(sample_strategy.program) > 200
                else sample_strategy.program
            )
            print(f"{program_preview if program_preview else '(Not available)'}")

            print(f"\n'program_masked' (first 200 chars):")
            program_masked_preview = (
                sample_strategy.program_masked[:200] + "..."
                if sample_strategy.program_masked
                   and len(sample_strategy.program_masked) > 200
                else sample_strategy.program_masked
            )
            print(f"{program_masked_preview if program_masked_preview else '(Not available)'}")

            print(f"\n'program_obfuscated' (first 200 chars):")
            if (hasattr(sample_strategy, 'program_obfuscated')
                    and sample_strategy.program_obfuscated):
                program_obfuscated_preview = (
                    sample_strategy.program_obfuscated[:200] + "..."
                    if len(sample_strategy.program_obfuscated) > 200
                    else sample_strategy.program_obfuscated
                )
                print(f"{program_obfuscated_preview}")
            else:
                print("(Not available - check warnings above)")

            print("\nYou can now access the modified program code using: "
                  "strategy.program, strategy.program_masked, "
                  "and strategy.program_obfuscated")


# ========== 命令行入口 ==========
if __name__ == "__main__":
    """
    命令行模式: 直接运行本模块以加载策略程序属性。

    用法:
      python program_attribute.py --refactored ./refactored --obfuscated ./obfuscated

    参数:
      --refactored  原始策略文件目录 (默认: ./refactored)
      --obfuscated  预混淆策略文件目录 (必填)
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Add program attributes to Axelrod strategies by reading "
                    "original and pre-obfuscated files."
    )
    parser.add_argument(
        "--refactored", default="./refactored",
        help="Directory containing original strategy files (default: ./refactored)"
    )
    parser.add_argument(
        "--obfuscated", required=True,
        help="Directory containing pre-obfuscated strategy files "
             "(e.g., MyStrategy-obf.py). REQUIRED."
    )

    args = parser.parse_args()
    add_program_attributes(args.refactored, args.obfuscated)
