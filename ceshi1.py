import baostock as bs
import pandas as pd
import numpy as np
import talib as ta
import streamlit as st
import backtrader as bt
import lightgbm as lgb
import requests
import hmac
import hashlib
import base64
import time
from datetime import datetime, timedelta
from functools import wraps
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


# ===================== 通用重试装饰器 =====================
def retry_request(retries=3, delay=2):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for i in range(retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if i == retries - 1:
                        raise e
                    if not hasattr(func, '_st_cache_data_wrapper'):
                        st.warning(f"网络波动，{delay}秒后重试 ({i + 1}/{retries})...")
                    time.sleep(delay)

        return wrapper

    return decorator


# ===================== Baostock 辅助函数（核心适配） =====================
def bs_login():
    """登录 Baostock"""
    lg = bs.login()
    if lg.error_code != '0':
        st.error(f"Baostock 登录失败：{lg.error_msg}")
        return False
    return True


def bs_logout():
    """登出 Baostock"""
    bs.logout()


# ===================== 全局配置 =====================
st.set_page_config(page_title="智能A股分析系统Pro", page_icon="📈", layout="wide")
st.title("📈 智能A股分析系统Pro（AI多因子+回测+推送）")
st.markdown("---")
st.warning("⚠️ 本系统仅供投资辅助分析，不构成任何投资建议！股市有风险，投资需谨慎。")

menu = st.sidebar.radio("选择功能", [
    "📊 个股深度分析",
    "🔍 AI多因子股票筛选",
    "🧠 AI模型训练与管理",
    "📈 策略回测",
    "🔔 实时推送配置",
    "📰 市场宏观资讯"
])


# ===================== 1. 数据获取模块（Baostock 适配） =====================
@st.cache_data(ttl=600)
@retry_request(retries=3, delay=2)
def get_all_stock_list():
    """获取 A 股全市场股票列表（Baostock 版）"""
    if not bs_login():
        return None

    # 获取最近一个交易日的股票列表
    trade_date = datetime.now().strftime('%Y-%m-%d')
    rs = bs.query_all_stock(day=trade_date)

    if rs.error_code != '0':
        # 如果当天不是交易日，尝试前一天
        trade_date = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        rs = bs.query_all_stock(day=trade_date)
        if rs.error_code != '0':
            bs_logout()
            return None

    data_list = []
    while (rs.error_code == '0') & rs.next():
        data_list.append(rs.get_row_data())
    bs_logout()

    df = pd.DataFrame(data_list, columns=rs.fields)
    # 过滤出 A 股（sh.6 开头或 sz.0/3 开头）
    df = df[
        (df['code'].str.startswith('sh.6')) | (df['code'].str.startswith('sz.0')) | (df['code'].str.startswith('sz.3'))]
    df = df.rename(columns={'code': 'code', 'code_name': 'name'})
    return df[['code', 'name']]


@st.cache_data(ttl=120)
@retry_request(retries=3, delay=2)
def get_stock_kline(stock_code, period='daily', days=365):
    """获取股票 K 线数据（Baostock 版，前复权）"""
    if not bs_login():
        return None

    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

    # Baostock 参数：frequency='d' 日线，adjustflag='3' 前复权
    rs = bs.query_history_k_data_plus(
        stock_code,
        "date,open,high,low,close,volume,amount",
        start_date=start_date,
        end_date=end_date,
        frequency='d',
        adjustflag='3'
    )

    if rs.error_code != '0':
        bs_logout()
        return None

    data_list = []
    while (rs.error_code == '0') & rs.next():
        data_list.append(rs.get_row_data())
    bs_logout()

    df = pd.DataFrame(data_list, columns=rs.fields)
    if df.empty:
        return None

    # 数据类型转换
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    df['date'] = pd.to_datetime(df['date'])
    df = df.dropna().sort_values('date').reset_index(drop=True)
    return df


@st.cache_data(ttl=60)
@retry_request(retries=3, delay=2)
def get_realtime_data():
    """获取全市场最近交易日行情（Baostock 版）"""
    if not bs_login():
        return None

    trade_date = datetime.now().strftime('%Y-%m-%d')
    rs = bs.query_all_stock(day=trade_date)

    if rs.error_code != '0':
        trade_date = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        rs = bs.query_all_stock(day=trade_date)
        if rs.error_code != '0':
            bs_logout()
            return None

    data_list = []
    while (rs.error_code == '0') & rs.next():
        data_list.append(rs.get_row_data())
    bs_logout()

    df = pd.DataFrame(data_list, columns=rs.fields)
    # 数据类型转换
    numeric_cols = ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount', 'turn', 'peTTM', 'pbMRQ']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    # 计算涨跌幅
    if 'close' in df.columns and 'preclose' in df.columns:
        df['pctChg'] = (df['close'] - df['preclose']) / df['preclose'] * 100
    return df


def get_stock_factors_and_labels(stock_code, kline_df):
    """计算因子和标签（适配 Baostock 数据格式）"""
    if kline_df is None or len(kline_df) < 80:
        return None

    close = kline_df["close"].values
    high = kline_df["high"].values
    low = kline_df["low"].values
    volume = kline_df["volume"].values

    # 技术因子（取 T-21 天的因子，避免未来函数）
    factors = {}
    factors["MA5"] = ta.MA(close, 5)[-21]
    factors["MA20"] = ta.MA(close, 20)[-21]
    factors["MA60"] = ta.MA(close, 60)[-21]
    factors["RSI14"] = ta.RSI(close, 14)[-21]
    factors["ATR14"] = ta.ATR(high, low, close, 14)[-21]
    factors["Return_20"] = (close[-21] - close[-41]) / close[-41] if len(close) > 41 else 0
    factors["VOL_Ratio"] = volume[-21] / ta.MA(volume, 20)[-21] if len(volume) > 21 else 1

    # 标签：T-21 到 T 的收益率 > 5% 为 1
    if len(close) > 21:
        future_return = (close[-1] - close[-21]) / close[-21]
        factors["label"] = 1 if future_return > 0.05 else 0
    else:
        return None

    # 补充基本面因子（从实时行情中获取）
    realtime_df = get_realtime_data()
    if realtime_df is not None:
        match = realtime_df[realtime_df["code"] == stock_code]
        if not match.empty:
            factors["PE"] = match.iloc[0].get("peTTM", np.nan)
            factors["PB"] = match.iloc[0].get("pbMRQ", np.nan)
            factors["Turnover"] = match.iloc[0].get("turn", np.nan)

    return factors


@st.cache_data(ttl=3600)
def get_factor_dataset():
    """获取全市场因子数据集"""
    st.info("🔍 正在获取数据（预计 3-5 分钟，请耐心等待...）")
    stock_list = get_all_stock_list()
    if stock_list is None:
        return pd.DataFrame()

    factor_data = []
    target_stocks = stock_list.head(100)  # 取前 100 只平衡速度
    progress_bar = st.progress(0)

    for idx, row in target_stocks.iterrows():
        code = row["code"]
        name = row["name"]
        if "ST" in name or "退" in name:
            continue

        time.sleep(0.5)  # 温和延迟
        try:
            kline_df = get_stock_kline(code, days=365)
            factors = get_stock_factors_and_labels(code, kline_df)
            if factors:
                factors["code"] = code
                factors["name"] = name
                factor_data.append(factors)
        except:
            continue

        progress_bar.progress((idx + 1) / len(target_stocks))

    progress_bar.empty()
    st.success(f"✅ 数据获取完成！共 {len(factor_data)} 只有效股票")
    return pd.DataFrame(factor_data)


# ===================== 2. AI 模型模块 =====================
@st.cache_resource
def train_ai_model(factor_df):
    if factor_df.empty or "label" not in factor_df.columns:
        return None, None

    feature_cols = [col for col in factor_df.columns if col not in ["code", "name", "label"]]
    X = factor_df[feature_cols].fillna(factor_df.median())
    y = factor_df["label"]

    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

    params = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.05,
        "max_depth": 4, "num_leaves": 8, "min_data_in_leaf": 5,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.2,
        "random_state": 42, "verbosity": -1
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    model = lgb.train(
        params, train_data, num_boost_round=300, valid_sets=[val_data],
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)]
    )

    y_pred = model.predict(X_test, num_iteration=model.best_iteration)
    return model, {"auc": roc_auc_score(y_test, y_pred), "feature_cols": feature_cols}


def predict_current_score(model, model_info, stock_code):
    """预测股票当前 AI 评分"""
    kline_df = get_stock_kline(stock_code, days=365)
    if kline_df is None or len(kline_df) < 60 or not model:
        return None

    close = kline_df["close"].values
    high = kline_df["high"].values
    low = kline_df["low"].values
    volume = kline_df["volume"].values

    # 计算最新因子
    factors = {
        "MA5": ta.MA(close, 5)[-1],
        "MA20": ta.MA(close, 20)[-1],
        "MA60": ta.MA(close, 60)[-1],
        "RSI14": ta.RSI(close, 14)[-1],
        "ATR14": ta.ATR(high, low, close, 14)[-1],
        "Return_20": (close[-1] - close[-21]) / close[-21] if len(close) > 21 else 0,
        "VOL_Ratio": volume[-1] / ta.MA(volume, 20)[-1] if len(volume) > 21 else 1,
    }

    # 补充基本面
    realtime_df = get_realtime_data()
    if realtime_df is not None:
        match = realtime_df[realtime_df["code"] == stock_code]
        if not match.empty:
            factors["PE"] = match.iloc[0].get("peTTM", np.nan)
            factors["PB"] = match.iloc[0].get("pbMRQ", np.nan)
            factors["Turnover"] = match.iloc[0].get("turn", np.nan)

    factor_df = pd.DataFrame([factors])
    for col in model_info["feature_cols"]:
        if col not in factor_df.columns:
            factor_df[col] = np.nan
    X = factor_df[model_info["feature_cols"]].fillna(0)
    return round(model.predict(X, num_iteration=model.best_iteration)[0] * 100, 2)


# ===================== 3. 回测模块 =====================
class AIFactorStrategy(bt.Strategy):
    params = (("top_n", 10), ("rebalance_day", 1),)

    def __init__(self):
        self.counter = 0

    def next(self):
        if self.data.datetime.date().day != self.p.rebalance_day or self.counter < 20:
            self.counter += 1
            return

        for data in self.datas:
            if self.getposition(data).size > 0:
                self.close(data)

        import random
        selected = random.sample(self.datas, min(self.p.top_n, len(self.datas))) if self.datas else []
        for data in selected:
            self.order_target_percent(data, target=1 / len(selected))


def run_backtest():
    cerebro = bt.Cerebro()
    cerebro.addstrategy(AIFactorStrategy)
    cerebro.broker.setcash(100000)
    cerebro.broker.setcommission(commission=0.0003)

    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    try:
        # 获取沪深 300 指数（Baostock 代码：sh.000300）
        kline_df = get_stock_kline('sh.000300', days=365)
        if kline_df is None:
            return None
        kline_df = kline_df.set_index('date')
        data = bt.feeds.PandasData(dataname=kline_df, fromdate=start_date, todate=end_date)
        cerebro.adddata(data)
    except Exception as e:
        st.error(f"回测数据获取失败：{e}")
        return None

    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.02)

    results = cerebro.run()
    if not results:
        return None

    strat = results[0]
    return {
        "final_value": cerebro.broker.getvalue(),
        "annual_return": strat.analyzers.returns.get_analysis().get("rnorm100", 0),
        "max_drawdown": strat.analyzers.drawdown.get_analysis().get("max", {}).get("drawdown", 0),
        "sharpe_ratio": strat.analyzers.sharpe.get_analysis().get("sharperatio", 0),
        "cerebro": cerebro
    }


# ===================== 4. 钉钉推送模块 =====================
@retry_request(retries=2, delay=1)
def send_dingtalk(webhook, secret, message):
    if not webhook:
        return False
    timestamp = str(round(time.time() * 1000))
    sign = ""
    if secret:
        secret_enc = secret.encode("utf-8")
        string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
        sign = base64.b64encode(hmac.new(secret_enc, string_to_sign, hashlib.sha256).digest()).decode()
    url = f"{webhook}&timestamp={timestamp}&sign={sign}" if secret else webhook
    try:
        res = requests.post(url, json={"msgtype": "text", "text": {"content": f"【股票分析系统】\n{message}"}},
                            timeout=10)
        return res.json().get("errcode") == 0
    except:
        return False


# ===================== 5. 技术分析模块 =====================
def technical_analysis(kline_df):
    if kline_df is None or len(kline_df) < 60:
        return {}
    close = kline_df["close"].values
    signals = {
        "MA5": ta.MA(close, 5)[-1],
        "MA20": ta.MA(close, 20)[-1],
        "MA60": ta.MA(close, 60)[-1],
        "RSI14": ta.RSI(close, 14)[-1]
    }
    if signals["MA5"] > signals["MA20"] > signals["MA60"]:
        signals["trend"] = "📈 多头排列"
    elif signals["MA5"] < signals["MA20"] < signals["MA60"]:
        signals["trend"] = "📉 空头排列"
    else:
        signals["trend"] = "➡️ 震荡整理"
    signals["rsi_signal"] = "⚠️ 超买" if signals["RSI14"] > 70 else ("💡 超卖" if signals["RSI14"] < 30 else "➡️ 正常")
    return signals


# ===================== 6. 界面逻辑 =====================
# -------------------- 个股分析 --------------------
if menu == "📊 个股深度分析":
    st.header("📊 个股深度分析")
    try:
        stock_list = get_all_stock_list()
        if stock_list is None or stock_list.empty:
            st.error("无法获取股票列表")
        else:
            # 默认选贵州茅台（sh.600519）
            default_idx = int(stock_list[stock_list["code"] == "sh.600519"].index[0]) if not stock_list[
                stock_list["code"] == "sh.600519"].empty else 0
            stock_name = st.selectbox("选择股票", stock_list["name"].values, index=default_idx)
            stock_code = stock_list[stock_list["name"] == stock_name]["code"].values[0]

            st.subheader(f"📌 {stock_name} ({stock_code})")
            with st.spinner("正在获取数据..."):
                kline_df = get_stock_kline(stock_code)
                realtime_df = get_realtime_data()
                realtime_data = realtime_df[realtime_df["code"] == stock_code].iloc[
                    0] if realtime_df is not None and not realtime_df[realtime_df["code"] == stock_code].empty else None

                if kline_df is None or realtime_data is None:
                    st.error("数据获取失败，请稍后重试")
                else:
                    tech = technical_analysis(kline_df)
                    model = st.session_state.get("ai_model")
                    model_info = st.session_state.get("ai_model_info")
                    ai_score = predict_current_score(model, model_info, stock_code) if model else None

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("最新价", f"{realtime_data.get('close', 0):.2f}",
                                f"{realtime_data.get('pctChg', 0):.2f}%")
                    col2.metric("成交量", f"{realtime_data.get('volume', 0) / 10000:.0f}万手")
                    col3.metric("AI评分", f"{ai_score:.2f}" if ai_score else "未训练")
                    col4.metric("换手率", f"{realtime_data.get('turn', 0):.2f}%")

                    st.markdown("---")
                    col_tech, col_stop = st.columns(2)
                    with col_tech:
                        st.subheader("📈 技术分析")
                        st.write(f"趋势：{tech.get('trend', '数据不足')}")
                        st.write(
                            f"MA5/20/60: {tech.get('MA5', 0):.2f}/{tech.get('MA20', 0):.2f}/{tech.get('MA60', 0):.2f}")
                        st.write(f"RSI14: {tech.get('RSI14', 0):.2f} ({tech.get('rsi_signal', '')})")
    except Exception as e:
        st.error(f"加载失败：{e}")

# -------------------- AI筛选 --------------------
elif menu == "🔍 AI多因子股票筛选":
    st.header("🔍 AI多因子股票筛选")
    model = st.session_state.get("ai_model")
    model_info = st.session_state.get("ai_model_info")
    if not model:
        st.warning("请先在“AI模型训练与管理”中训练模型")
    else:
        if st.button("开始筛选"):
            with st.spinner("正在筛选（约 2 分钟）..."):
                stock_list = get_all_stock_list().head(100)
                results = []
                for _, row in stock_list.iterrows():
                    code, name = row["code"], row["name"]
                    if "ST" in name or "退" in name:
                        continue
                    time.sleep(0.5)
                    score = predict_current_score(model, model_info, code)
                    if score and score > 60:
                        realtime_df = get_realtime_data()
                        match = realtime_df[realtime_df["code"] == code].iloc[0] if realtime_df is not None and not \
                        realtime_df[realtime_df["code"] == code].empty else None
                        if match is not None:
                            results.append({
                                "代码": code,
                                "名称": name,
                                "最新价": match.get("close", 0),
                                "涨跌幅": f"{match.get('pctChg', 0):.2f}%",
                                "AI评分": score
                            })
                results_df = pd.DataFrame(results).sort_values("AI评分", ascending=False).head(20)
                st.success(f"✅ 找到 {len(results_df)} 只高评分股票")
                st.dataframe(results_df, use_container_width=True)

# -------------------- 模型训练 --------------------
elif menu == "🧠 AI模型训练与管理":
    st.header("🧠 AI模型训练与管理")
    if st.button("获取数据并训练"):
        with st.spinner("正在处理..."):
            factor_df = get_factor_dataset()
            st.session_state["factor_df"] = factor_df
            if len(factor_df) < 20:
                st.error("有效数据不足，请稍后重试")
            else:
                st.dataframe(factor_df.head(10), use_container_width=True)
                model, model_info = train_ai_model(factor_df)
                if model:
                    st.session_state["ai_model"] = model
                    st.session_state["ai_model_info"] = model_info
                    st.success(f"✅ 训练完成！测试集 AUC：{model_info['auc']:.4f}")
                    st.subheader("📊 特征重要性 Top10")
                    feat_imp = pd.DataFrame({
                        "feature": model_info["feature_cols"],
                        "importance": model.feature_importance(importance_type="gain")
                    }).sort_values("importance", ascending=False).head(10)
                    st.bar_chart(feat_imp.set_index("feature"))

# -------------------- 回测 --------------------
elif menu == "📈 策略回测":
    st.header("📈 策略历史回测")
    st.info("💡 回测说明：演示 AI 多因子策略框架，基准为沪深 300 指数（sh.000300）")
    if st.button("开始回测"):
        with st.spinner("正在回测..."):
            res = run_backtest()
            if res:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("最终资金", f"{res['final_value']:.2f}元")
                col2.metric("年化收益", f"{res['annual_return']:.2f}%")
                col3.metric("最大回撤", f"{res['max_drawdown']:.2f}%")
                col4.metric("夏普比率", f"{res['sharpe_ratio']:.2f}")

# -------------------- 推送配置 --------------------
elif menu == "🔔 实时推送配置":
    st.header("🔔 钉钉推送配置")
    st.markdown("""
    1. 钉钉群聊 -> 智能群助手 -> 添加自定义机器人
    2. 安全设置选“自定义关键词”，输入“股票分析”
    3. 复制 Webhook 和 Secret（可选）填入下方
    """)
    webhook = st.text_input("Webhook", value=st.session_state.get("dingtalk_webhook", ""))
    secret = st.text_input("Secret（可选）", value=st.session_state.get("dingtalk_secret", ""))
    if st.button("保存并测试"):
        st.session_state["dingtalk_webhook"] = webhook
        st.session_state["dingtalk_secret"] = secret
        if send_dingtalk(webhook, secret, "配置成功！"):
            st.success("✅ 配置成功")
        else:
            st.error("推送失败，请检查 Webhook 和关键词设置")

# -------------------- 资讯（Baostock 无新闻接口，保留框架） --------------------
else:
    st.header("📰 市场宏观资讯")
    st.info("💡 Baostock 暂不提供新闻资讯接口，建议结合其他财经 API（如新浪财经、Tushare）扩展此功能。")