from flask import Flask, request, jsonify
import pandas as pd
import numpy as np

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

used_resistance_levels = set()
used_support_levels = set()
used_patterns = set()

# =============================================
# 工具函数
# =============================================
def find_resistance_level(highs, n=2, tolerance=0.005):
    highs = np.array(highs)
    potential_levels = []
    used = np.zeros(len(highs), dtype=bool)
    for i in range(len(highs)):
        if used[i]: continue
        level = highs[i]
        touches = [level]
        used[i] = True
        for j in range(i+1, len(highs)):
            if abs(highs[j] - level) / level < tolerance:
                touches.append(highs[j])
                used[j] = True
        if len(touches) >= n:
            potential_levels.append((np.mean(touches), len(touches)))
    if not potential_levels: return None
    return max(potential_levels, key=lambda x: x[1])[0]

def find_support_level(lows, n=2, tolerance=0.005):
    lows = np.array(lows)
    potential_levels = []
    used = np.zeros(len(lows), dtype=bool)
    for i in range(len(lows)):
        if used[i]: continue
        level = lows[i]
        touches = [level]
        used[i] = True
        for j in range(i+1, len(lows)):
            if abs(lows[j] - level) / level < tolerance:
                touches.append(lows[j])
                used[j] = True
        if len(touches) >= n:
            potential_levels.append((np.mean(touches), len(touches)))
    if not potential_levels: return None
    return max(potential_levels, key=lambda x: x[1])[0]

def find_local_extrema(data, is_high=True, window=5):
    extrema = []
    arr = np.array(data)
    for i in range(window, len(arr) - window):
        if is_high:
            if arr[i] == max(arr[i-window:i+window+1]):
                extrema.append((i, arr[i]))
        else:
            if arr[i] == min(arr[i-window:i+window+1]):
                extrema.append((i, arr[i]))
    return extrema

# =============================================
# 做多形态
# =============================================
def detect_double_bottom(ohlc_df):
    if len(ohlc_df) < 40: return None
    lows = ohlc_df['low'].values
    highs = ohlc_df['high'].values
    closes = ohlc_df['close'].values
    opens = ohlc_df['open'].values
    local_lows = find_local_extrema(lows, is_high=False, window=5)
    if len(local_lows) < 2: return None
    idx1, low1 = local_lows[-2]
    idx2, low2 = local_lows[-1]
    if idx2 - idx1 < 10 or idx2 - idx1 > 50: return None
    if abs(low2 - low1) / low1 > 0.01: return None
    if low2 < low1 * 0.995: return None
    neckline = max(highs[idx1:idx2+1])
    if closes[-1] <= neckline: return None
    if closes[-1] <= opens[-1]: return None
    pattern_key = f"DB_{idx2}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "buy",
        "pattern": "双底",
        "reason": "双底形态+两低点相近+颈线突破+阳线确认+做多信号",
        "entry": round(closes[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_inverse_head_shoulders(ohlc_df):
    if len(ohlc_df) < 60: return None
    lows = ohlc_df['low'].values
    highs = ohlc_df['high'].values
    closes = ohlc_df['close'].values
    opens = ohlc_df['open'].values
    local_lows = find_local_extrema(lows, is_high=False, window=5)
    if len(local_lows) < 3: return None
    left_idx, left_low = local_lows[-3]
    head_idx, head_low = local_lows[-2]
    right_idx, right_low = local_lows[-1]
    if not (left_idx < head_idx < right_idx): return None
    if right_idx - left_idx > 60: return None
    if head_low >= left_low * 0.998 or head_low >= right_low * 0.998: return None
    if abs(left_low - right_low) / left_low > 0.02: return None
    neckline = max(highs[left_idx:right_idx+1])
    if closes[-1] <= neckline: return None
    if closes[-1] <= opens[-1]: return None
    pattern_key = f"IHS_{right_idx}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "buy",
        "pattern": "头肩底",
        "reason": "头肩底形态+头部最低+左右肩对称+颈线突破+阳线确认+做多信号",
        "entry": round(closes[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_resistance_break_retest(ohlc_df, symbol):
    global used_resistance_levels
    if len(ohlc_df) < 60: return None
    highs = ohlc_df['high'].values
    resistance = find_resistance_level(highs, n=2, tolerance=0.005)
    if resistance is None: return None
    level_key = f"R_{symbol}_{round(resistance, 5)}"
    if level_key in used_resistance_levels: return None
    break_idx = None
    for i in range(1, len(ohlc_df)):
        if ohlc_df.iloc[i]['close'] > resistance * 1.001:
            if ohlc_df.iloc[i]['close'] > ohlc_df.iloc[i]['open']:
                break_idx = i
                break
    if break_idx is None: return None
    lookback = min(24, len(ohlc_df) - break_idx - 1)
    for j in range(1, lookback + 1):
        idx = break_idx + j
        retest_low = ohlc_df.iloc[idx]['low']
        retest_close = ohlc_df.iloc[idx]['close']
        retest_open = ohlc_df.iloc[idx]['open']
        if abs(retest_low - resistance) / resistance < 0.003:
            body = abs(retest_close - retest_open)
            lower_shadow = min(retest_open, retest_close) - retest_low
            is_bullish = (retest_close > retest_open) or (lower_shadow > body * 0.5)
            if is_bullish:
                used_resistance_levels.add(level_key)
                return {
                    "action": "buy",
                    "pattern": "顶底转换-多",
                    "reason": "阻力位突破+回踩原阻力位+支撑确认+阳线信号+做多",
                    "entry": round(retest_close, 5),
                    "stop_loss": 0,
                    "take_profit": 0
                }
    return None

def detect_ascending_triangle(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent = ohlc_df.iloc[-30:]
    resistance = recent['high'].max()
    touches = sum(1 for h in recent['high'] if abs(h - resistance) / resistance < 0.003)
    if touches < 2: return None
    if ohlc_df['close'].values[-1] <= resistance: return None
    if ohlc_df['close'].values[-1] <= ohlc_df['open'].values[-1]: return None
    pattern_key = f"AT_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "buy",
        "pattern": "上升三角形",
        "reason": "上升三角形+高点水平低点渐高+突破上沿+做多信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_symmetrical_triangle_bull(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent_highs = ohlc_df['high'].values[-30:]
    recent_lows = ohlc_df['low'].values[-30:]
    high_decreasing = all(recent_highs[i] <= recent_highs[i-3] * 1.002 for i in range(5, len(recent_highs)))
    low_increasing = all(recent_lows[i] >= recent_lows[i-3] * 0.998 for i in range(5, len(recent_lows)))
    if not (high_decreasing and low_increasing): return None
    if ohlc_df['close'].values[-1] <= recent_highs[0]: return None
    pattern_key = f"STB_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "buy",
        "pattern": "对称三角-多",
        "reason": "对称三角形收敛+向上突破+做多信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_rising_wedge(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent_highs = ohlc_df['high'].values[-30:]
    recent_lows = ohlc_df['low'].values[-30:]
    high_rising = all(recent_highs[i] >= recent_highs[i-3] * 0.998 for i in range(5, len(recent_highs)))
    low_rising = all(recent_lows[i] >= recent_lows[i-3] * 0.998 for i in range(5, len(recent_lows)))
    converging = (recent_lows[-1] - recent_highs[-1]) > (recent_lows[-5] - recent_highs[-5])
    if not (high_rising and low_rising and converging): return None
    if ohlc_df['close'].values[-1] <= recent_highs[-1]: return None
    pattern_key = f"RW_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "buy",
        "pattern": "上升楔形",
        "reason": "上升楔形收敛+向上突破+做多信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_rising_channel(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent_highs = ohlc_df['high'].values[-30:]
    recent_lows = ohlc_df['low'].values[-30:]
    high_rising = all(recent_highs[i] >= recent_highs[i-3] * 0.998 for i in range(5, len(recent_highs)))
    low_rising = all(recent_lows[i] >= recent_lows[i-3] * 0.998 for i in range(5, len(recent_lows)))
    if not (high_rising and low_rising): return None
    if ohlc_df['close'].values[-1] < recent_lows[-1] * 1.005: return None
    pattern_key = f"RC_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "buy",
        "pattern": "上升通道",
        "reason": "上升通道+高低点同步上移+通道下沿支撑+做多信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

# =============================================
# 做空形态
# =============================================
def detect_double_top(ohlc_df):
    if len(ohlc_df) < 40: return None
    highs_arr = ohlc_df['high'].values
    lows = ohlc_df['low'].values
    closes = ohlc_df['close'].values
    opens = ohlc_df['open'].values
    local_highs = find_local_extrema(highs_arr, is_high=True, window=5)
    if len(local_highs) < 2: return None
    idx1, high1 = local_highs[-2]
    idx2, high2 = local_highs[-1]
    if idx2 - idx1 < 10 or idx2 - idx1 > 50: return None
    if abs(high2 - high1) / high1 > 0.01: return None
    if high2 > high1 * 1.005: return None
    neckline = min(lows[idx1:idx2+1])
    if closes[-1] >= neckline: return None
    if closes[-1] >= opens[-1]: return None
    pattern_key = f"DT_{idx2}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "sell",
        "pattern": "双顶",
        "reason": "双顶形态+两高点相近+颈线跌破+阴线确认+做空信号",
        "entry": round(closes[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_head_shoulders(ohlc_df):
    if len(ohlc_df) < 60: return None
    highs_arr = ohlc_df['high'].values
    lows = ohlc_df['low'].values
    closes = ohlc_df['close'].values
    opens = ohlc_df['open'].values
    local_highs = find_local_extrema(highs_arr, is_high=True, window=5)
    if len(local_highs) < 3: return None
    left_idx, left_high = local_highs[-3]
    head_idx, head_high = local_highs[-2]
    right_idx, right_high = local_highs[-1]
    if not (left_idx < head_idx < right_idx): return None
    if right_idx - left_idx > 60: return None
    if head_high <= left_high * 1.002 or head_high <= right_high * 1.002: return None
    if abs(left_high - right_high) / left_high > 0.02: return None
    neckline = min(lows[left_idx:right_idx+1])
    if closes[-1] >= neckline: return None
    if closes[-1] >= opens[-1]: return None
    pattern_key = f"HS_{right_idx}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "sell",
        "pattern": "头肩顶",
        "reason": "头肩顶形态+头部最高+左右肩对称+颈线跌破+阴线确认+做空信号",
        "entry": round(closes[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_support_break_retest(ohlc_df, symbol):
    global used_support_levels
    if len(ohlc_df) < 60: return None
    lows = ohlc_df['low'].values
    support = find_support_level(lows, n=2, tolerance=0.005)
    if support is None: return None
    level_key = f"S_{symbol}_{round(support, 5)}"
    if level_key in used_support_levels: return None
    break_idx = None
    for i in range(1, len(ohlc_df)):
        if ohlc_df.iloc[i]['close'] < support * 0.999:
            if ohlc_df.iloc[i]['close'] < ohlc_df.iloc[i]['open']:
                break_idx = i
                break
    if break_idx is None: return None
    lookback = min(24, len(ohlc_df) - break_idx - 1)
    for j in range(1, lookback + 1):
        idx = break_idx + j
        retest_high = ohlc_df.iloc[idx]['high']
        retest_close = ohlc_df.iloc[idx]['close']
        retest_open = ohlc_df.iloc[idx]['open']
        if abs(retest_high - support) / support < 0.003:
            body = abs(retest_close - retest_open)
            upper_shadow = retest_high - max(retest_open, retest_close)
            is_bearish = (retest_close < retest_open) or (upper_shadow > body * 0.5)
            if is_bearish:
                used_support_levels.add(level_key)
                return {
                    "action": "sell",
                    "pattern": "底顶转换-空",
                    "reason": "支撑位跌破+反弹触碰原支撑位+阻力确认+阴线信号+做空",
                    "entry": round(retest_close, 5),
                    "stop_loss": 0,
                    "take_profit": 0
                }
    return None

def detect_descending_triangle(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent = ohlc_df.iloc[-30:]
    support = recent['low'].min()
    touches = sum(1 for l in recent['low'] if abs(l - support) / support < 0.003)
    if touches < 2: return None
    if ohlc_df['close'].values[-1] >= support: return None
    if ohlc_df['close'].values[-1] >= ohlc_df['open'].values[-1]: return None
    pattern_key = f"DTRI_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "sell",
        "pattern": "下降三角形",
        "reason": "下降三角形+低点水平高点渐低+跌破下沿+做空信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_symmetrical_triangle_bear(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent_highs = ohlc_df['high'].values[-30:]
    recent_lows = ohlc_df['low'].values[-30:]
    high_decreasing = all(recent_highs[i] <= recent_highs[i-3] * 1.002 for i in range(5, len(recent_highs)))
    low_increasing = all(recent_lows[i] >= recent_lows[i-3] * 0.998 for i in range(5, len(recent_lows)))
    if not (high_decreasing and low_increasing): return None
    if ohlc_df['close'].values[-1] >= recent_lows[0]: return None
    pattern_key = f"STBE_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "sell",
        "pattern": "对称三角-空",
        "reason": "对称三角形收敛+向下突破+做空信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_falling_wedge(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent_highs = ohlc_df['high'].values[-30:]
    recent_lows = ohlc_df['low'].values[-30:]
    high_falling = all(recent_highs[i] <= recent_highs[i-3] * 1.002 for i in range(5, len(recent_highs)))
    low_falling = all(recent_lows[i] <= recent_lows[i-3] * 1.002 for i in range(5, len(recent_lows)))
    converging = (recent_highs[-1] - recent_lows[-1]) < (recent_highs[-5] - recent_lows[-5])
    if not (high_falling and low_falling and converging): return None
    if ohlc_df['close'].values[-1] >= recent_lows[-1]: return None
    pattern_key = f"FW_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "sell",
        "pattern": "下降楔形",
        "reason": "下降楔形收敛+向下突破+做空信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

def detect_falling_channel(ohlc_df):
    if len(ohlc_df) < 40: return None
    recent_highs = ohlc_df['high'].values[-30:]
    recent_lows = ohlc_df['low'].values[-30:]
    high_falling = all(recent_highs[i] <= recent_highs[i-3] * 1.002 for i in range(5, len(recent_highs)))
    low_falling = all(recent_lows[i] <= recent_lows[i-3] * 1.002 for i in range(5, len(recent_lows)))
    if not (high_falling and low_falling): return None
    if ohlc_df['close'].values[-1] > recent_highs[-1] * 0.995: return None
    pattern_key = f"FC_{len(ohlc_df)}"
    if pattern_key in used_patterns: return None
    used_patterns.add(pattern_key)
    return {
        "action": "sell",
        "pattern": "下降通道",
        "reason": "下降通道+高低点同步下移+通道上沿阻力+做空信号",
        "entry": round(ohlc_df['close'].values[-1], 5),
        "stop_loss": 0,
        "take_profit": 0
    }

# =============================================
# 主入口
# =============================================
@app.route('/get_signal', methods=['POST'])
def get_signal():
    try:
        data = request.get_json()
        
        if data and 'ohlc' in data:
            ohlc_list = data['ohlc']
            df = pd.DataFrame(ohlc_list, columns=['time', 'open', 'high', 'low', 'close'])
            symbol = data.get('symbol', 'UNKNOWN')
            
            trend = data.get('trend', 'sideways')
            trend_cn = "牛市" if trend == "bull" else ("熊市" if trend == "bear" else "震荡")
            print(f"[趋势] {trend_cn} (来自EA日线EMA)")
            
            buy_strategies = [
                ("双底", lambda: detect_double_bottom(df)),
                ("头肩底", lambda: detect_inverse_head_shoulders(df)),
                ("顶底转换-多", lambda: detect_resistance_break_retest(df, symbol)),
                ("上升三角形", lambda: detect_ascending_triangle(df)),
                ("对称三角-多", lambda: detect_symmetrical_triangle_bull(df)),
                ("上升楔形", lambda: detect_rising_wedge(df)),
                ("上升通道", lambda: detect_rising_channel(df)),
            ]
            
            sell_strategies = [
                ("双顶", lambda: detect_double_top(df)),
                ("头肩顶", lambda: detect_head_shoulders(df)),
                ("底顶转换-空", lambda: detect_support_break_retest(df, symbol)),
                ("下降三角形", lambda: detect_descending_triangle(df)),
                ("对称三角-空", lambda: detect_symmetrical_triangle_bear(df)),
                ("下降楔形", lambda: detect_falling_wedge(df)),
                ("下降通道", lambda: detect_falling_channel(df)),
            ]
            
            if trend == "bull":
                print("  -> 牛市，只检查做多形态")
                for name, func in buy_strategies:
                    print(f"  [检查] {name}...", end=" ")
                    signal = func()
                    if signal:
                        print(f"触发! 原因: {signal.get('reason', '')}")
                        return jsonify(signal)
                    else:
                        print("未触发")
            
            elif trend == "bear":
                print("  -> 熊市，只检查做空形态")
                for name, func in sell_strategies:
                    print(f"  [检查] {name}...", end=" ")
                    signal = func()
                    if signal:
                        print(f"触发! 原因: {signal.get('reason', '')}")
                        return jsonify(signal)
                    else:
                        print("未触发")
            
            else:
                print("  -> 震荡，检查全部形态")
                for name, func in buy_strategies + sell_strategies:
                    print(f"  [检查] {name}...", end=" ")
                    signal = func()
                    if signal:
                        print(f"触发! 原因: {signal.get('reason', '')}")
                        return jsonify(signal)
                    else:
                        print("未触发")
        
        return jsonify({"action": "hold", "entry": 0, "stop_loss": 0, "take_profit": 0})
    
    except Exception as e:
        print(f"出错了: {e}")
        return jsonify({"action": "hold", "entry": 0, "stop_loss": 0, "take_profit": 0})

if __name__ == '__main__':
    print("=" * 50)
    print("AI 形态识别 + 趋势过滤 + 溯源显示 服务器启动中...")
    print("牛市: 只做多 | 熊市: 只做空 | 震荡: 多空都做")
    print("监听地址: http://127.0.0.1:80/get_signal")
    print("=" * 50)
    app.run(host='127.0.0.1', port=80, debug=False)