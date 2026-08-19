#!/usr/bin/env python3
"""拉取行业映射（中信L1优先，stock_basic补充）到本地 parquet。"""
import pymysql
import pandas as pd

conn = pymysql.connect(host='192.168.1.6', user='root', password='Jstone97808', database='tushare_db')

# 中信一级（29类）
ci = pd.read_sql('SELECT ts_code, l1_code AS ind_code, l1_name AS ind_name, in_date FROM ci_index_member', conn)
ci = ci.drop_duplicates('ts_code')  # 全部在册无剔除

# stock_basic 行业（兜底，细分行业直接当类别用）
sb = pd.read_sql("SELECT ts_code, industry FROM stock_basic", conn)
sb = sb.drop_duplicates('ts_code')

m = ci[['ts_code', 'ind_code', 'ind_name']].merge(sb, on='ts_code', how='outer')
# CI 优先；缺失用 stock_basic.industry（前缀SB区分）；再缺归 OTHER
m['ind_code'] = m['ind_code'].fillna('SB_' + m['industry'].fillna('OTHER'))
m['ind_name'] = m['ind_name'].fillna(m['industry'].fillna('其他'))
m = m[['ts_code', 'ind_code', 'ind_name']]

m.to_parquet('/home/administrator/projects/full-freq-factor/data_cache/industry_map.parquet')
print(f'saved {len(m)} rows, CI覆盖 {m.ind_code.str.startswith("CI").sum()}, SB补充 {(m.ind_code.str.startswith("SB")).sum()}, OTHER {(m.ind_code=="OTHER").sum()}')
print('类别数:', m.ind_code.nunique())
