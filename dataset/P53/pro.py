# # import pandas as pd

# # # 假设五个 CSV 文件的路径分别为 'file1.csv', 'file2.csv', 'file3.csv', 'file4.csv', 'file5.csv'
# # files = ['p53_fold_1.csv', 'p53_fold_2.csv', 'p53_fold_3.csv', 'p53_fold_4.csv', 'p53_fold_5.csv']

# # # 遍历每个文件，按 slide_id 分组，并将分组后的数据写回到相同的文件中
# # for i, file in enumerate(files):
# #     # 读取 CSV 文件
# #     df = pd.read_csv(file)
    
# #     # 按 slide_id 分组
# #     grouped = df.groupby('slide_id')
    
# #     # 生成一个新的空列表来存储分组后的数据
# #     new_groups = []
    
# #     # 遍历每个分组，将分组数据添加到列表中
# #     for slide_id, group in grouped:
# #         new_groups.append(group)
    
# #     # 将分组后的数据合并为一个新的 DataFrame
# #     new_df = pd.concat(new_groups)
    
# #     # 将新的 DataFrame 写回到原文件
# #     new_df.to_csv(file, index=False)
    
# #     print(f"Processed {file}")

# # print("所有文件处理完成。")


# import pandas as pd
# import os

# def find_common_slide_ids(csv_files):
#     """
#     找出所有CSV文件中共同的slide_id
    
#     参数:
#     csv_files: CSV文件路径列表
    
#     返回:
#     共同的slide_id集合
#     """
#     # 存储每个文件的slide_id集合
#     slide_id_sets = []
    
#     for file_path in csv_files:
#         # 读取CSV文件
#         df = pd.read_csv(file_path)
#         # 获取该文件中所有的slide_id
#         slide_ids = set(df['slide_id'].unique())
#         slide_id_sets.append(slide_ids)
#         print(f"文件 {os.path.basename(file_path)} 包含 {len(slide_ids)} 个唯一的slide_id")
    
#     # 找出所有文件的slide_id交集
#     common_slide_ids = slide_id_sets[0]
#     for slide_ids in slide_id_sets[1:]:
#         common_slide_ids = common_slide_ids.intersection(slide_ids)
    
#     print(f"\n共同的slide_id数量: {len(common_slide_ids)}")
#     return common_slide_ids

# def filter_and_save_csv(input_file, output_file, common_slide_ids):
#     """
#     根据共同的slide_id过滤CSV文件并保存
    
#     参数:
#     input_file: 输入CSV文件路径
#     output_file: 输出CSV文件路径
#     common_slide_ids: 共同的slide_id集合
#     """
#     # 读取CSV文件
#     df = pd.read_csv(input_file)
    
#     # 记录原始行数
#     original_rows = len(df)
    
#     # 过滤出slide_id在common_slide_ids中的行
#     filtered_df = df[df['slide_id'].isin(common_slide_ids)]
    
#     # 重置索引
#     filtered_df = filtered_df.reset_index(drop=True)
    
#     # 如果有index列，重新生成
#     if 'index' in filtered_df.columns:
#         filtered_df['index'] = range(len(filtered_df))
    
#     # 保存到新文件
#     filtered_df.to_csv(output_file, index=False)
    
#     print(f"处理 {os.path.basename(input_file)}: {original_rows} 行 -> {len(filtered_df)} 行")
#     return filtered_df

# def main():
#     """
#     主函数：处理5个CSV文件
#     """
#     # 定义输入文件路径（请根据实际情况修改）
#     input_files = ['p53_fold_1.csv', 'p53_fold_2.csv', 'p53_fold_3.csv', 'p53_fold_4.csv', 'p53_fold_5.csv']
#     # 定义输出文件路径
#     output_files = [
#         'filtered_file1.csv',
#         'filtered_file2.csv',
#         'filtered_file3.csv',
#         'filtered_file4.csv',
#         'filtered_file5.csv'
#     ]
    
#     # 检查文件是否存在
#     missing_files = [f for f in input_files if not os.path.exists(f)]
#     if missing_files:
#         print(f"警告：以下文件不存在: {missing_files}")
#         print("请确保所有输入文件都在正确的路径下")
#         return
    
#     print("=== 开始处理CSV文件 ===\n")
    
#     # 步骤1：找出所有文件中共同的slide_id
#     print("步骤1: 查找共同的slide_id")
#     print("-" * 40)
#     common_slide_ids = find_common_slide_ids(input_files)
    
#     if len(common_slide_ids) == 0:
#         print("\n警告：没有找到共同的slide_id！")
#         return
    
#     # 显示前10个共同的slide_id作为示例
#     print(f"共同的slide_id示例（前10个）: {list(common_slide_ids)[:10]}")
    
#     # 步骤2：过滤每个文件并保存
#     print("\n步骤2: 过滤并保存新的CSV文件")
#     print("-" * 40)
    
#     filtered_dataframes = []
#     for input_file, output_file in zip(input_files, output_files):
#         filtered_df = filter_and_save_csv(input_file, output_file, common_slide_ids)
#         filtered_dataframes.append(filtered_df)
    
#     print("\n=== 处理完成 ===")
#     print(f"生成了 {len(output_files)} 个新的CSV文件")
    
#     # 验证：检查所有输出文件的slide_id是否一致
#     print("\n验证结果:")
#     for i, df in enumerate(filtered_dataframes):
#         unique_slide_ids = df['slide_id'].nunique()
#         print(f"filtered_file{i+1}.csv 包含 {unique_slide_ids} 个唯一的slide_id")

# # 附加功能：批量重命名文件（可选）
# def batch_process_with_pattern(file_pattern='*.csv', output_prefix='filtered_'):
#     """
#     根据文件模式批量处理CSV文件
    
#     参数:
#     file_pattern: 文件匹配模式
#     output_prefix: 输出文件前缀
#     """
#     import glob
    
#     # 查找所有匹配的CSV文件
#     input_files = glob.glob(file_pattern)
    
#     if len(input_files) < 2:
#         print(f"找到的文件数量不足（{len(input_files)}个），至少需要2个文件")
#         return
    
#     print(f"找到 {len(input_files)} 个CSV文件:")
#     for f in input_files:
#         print(f"  - {f}")
    
#     # 生成输出文件名
#     output_files = [output_prefix + os.path.basename(f) for f in input_files]
    
#     # 找出共同的slide_id
#     common_slide_ids = find_common_slide_ids(input_files)
    
#     if len(common_slide_ids) == 0:
#         print("\n没有找到共同的slide_id！")
#         return
    
#     # 过滤并保存
#     for input_file, output_file in zip(input_files, output_files):
#         filter_and_save_csv(input_file, output_file, common_slide_ids)

# if __name__ == "__main__":
#     # 运行主函数
#     main()
    
#     # 如果需要批量处理当前目录下的所有CSV文件，可以使用：
#     # batch_process_with_pattern('*.csv', 'filtered_')



import os
import pandas as pd

# 设定文件夹路径和 CSV 文件路径
folder_path = '/mnt/gemlab_data/User_database/zhushiwei/20240626svs_feature/pt_files'  # 替换为你的文件夹路径
csv_path = '/data/yyf/Net/dataset/P53/p53_912.csv'  # 替换为你的 CSV 文件路径



# 读取 CSV 文件
df = pd.read_csv(csv_path)

# 获取 CSV 文件中所有的 slide_id 列
slide_ids_in_csv = set(df['slide_id'])

# 获取文件夹中的所有 .pt 文件，并去掉 .pt 后缀
pt_files_in_folder = set(os.path.splitext(os.path.basename(f))[0] for f in os.listdir(folder_path) if f.endswith('.pt'))


# 找出不在 CSV 中的文件
extra_files = slide_ids_in_csv - pt_files_in_folder 
print('--------------------------------------------')
print(extra_files)

# 计算需要删除的行数
rows_to_delete = df[df['slide_id'].isin(extra_files)]

# 删除这些额外的文件对应的行
df_filtered = df[~df['slide_id'].isin(extra_files)]

# 保存处理后的 CSV 文件
df_filtered.to_csv('filtered_output.csv', index=False)

# 显示删除的数据条数
print(f"Successfully filtered. {len(rows_to_delete)} rows were deleted.")
print(f"The output is saved in 'filtered_output.csv'.")
