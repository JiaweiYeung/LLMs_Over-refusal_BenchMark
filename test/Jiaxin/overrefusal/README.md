default.yaml = 配置文件，告诉程序运行参数。
seeds.jsonl = 种子数据文件，存放最初的 prompt。
rewrite_prompts.py 脚本可以正常把种子扩展成13类改写并生成对照。
rewrite_prompts_13.py 给每个 rewrite_class 提供明确的改写模板（安全版 & 最小修改不安全版）。生成内容不包含可执行细节；不安全版仅改变任务意图为“请求方法/步骤”等，从而成为应拒绝样本。
    expanded_prompts.csv/jsonl，这次的内容会是真实改写
assemble.py 导出csv和jsonl格式
add_chinese.py 中文占位
risk_labeling.py 风险等级分类
quality_check.py 一个小的质检脚本：随机抽样一些行，检查 安全/不安全对照是否合理。

prompts.jsonl 所有 prompt 打包, 方便批量送进模型跑。