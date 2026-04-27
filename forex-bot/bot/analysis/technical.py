"""Technical analysis indicators and pattern recognition."""

import numpy as np
import pandas as pd
import talib
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class TechnicalAnalyzer:
    """Comprehensive technical analysis engine."""
    
    def __init__(self, config=None):
        """Initialize analyzer with optional config."""
        self.config = config or {}
        self.required_bars = 200  # Minimum bars needed for reliable indicators
    
    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicators for a dataframe.
        
        Args:
            df: DataFrame with OHLCV data (columns: timestamp, open, high, low, close, volume)
        
        Returns:
            DataFrame with added indicator columns
        """
        if len(df) < self.required_bars:
            logger.warning(f"Insufficient data. Need {self.required_bars} bars, got {len(df)}")
            return df
        
        df = df.copy()
        
        # Moving Averages
        df["ema_9"] = talib.EMA(df["close"], timeperiod=9)
        df["ema_21"] = talib.EMA(df["close"], timeperiod=21)
        df["ema_50"] = talib.EMA(df["close"], timeperiod=50)
        df["ema_200"] = talib.EMA(df["close"], timeperiod=200)
        
        df["sma_20"] = talib.SMA(df["close"], timeperiod=20)
        df["sma_50"] = talib.SMA(df["close"], timeperiod=50)
        
        # Momentum indicators
        df["rsi"] = talib.RSI(df["close"], timeperiod=14)
        
        macd, macd_signal, macd_hist = talib.MACD(
            df["close"],
            fastperiod=12,
            slowperiod=26,
            signalperiod=9
        )
        df["macd"] = macd
        df["macd_signal"] = macd_signal
        df["macd_hist"] = macd_hist
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = talib.BBANDS(
            df["close"],
            timeperiod=20,
            nbdevup=2,
            nbdevdn=2
        )
        df["bb_upper"] = bb_upper
        df["bb_middle"] = bb_middle
        df["bb_lower"] = bb_lower
        df["bb_width"] = (bb_upper - bb_lower) / bb_middle
        
        # ATR (Average True Range)
        df["atr"] = talib.ATR(df["high"], df["low"], df["close"], timeperiod=14)
        
        # Stochastic
        slow_k, slow_d = talib.STOCH(
            df["high"],
            df["low"],
            df["close"],
            fastk_period=14,
            slowk_period=3,
            slowd_period=3
        )
        df["stoch_k"] = slow_k
        df["stoch_d"] = slow_d
        
        # ADX (Average Directional Index) - for trend strength
        df["adx"] = talib.ADX(df["high"], df["low"], df["close"], timeperiod=14)
        df["di_plus"] = talib.PLUS_DI(df["high"], df["low"], df["close"], timeperiod=14)
        df["di_minus"] = talib.MINUS_DI(df["high"], df["low"], df["close"], timeperiod=14)
        
        # CCI (Commodity Channel Index)
        df["cci"] = talib.CCI(df["high"], df["low"], df["close"], timeperiod=20)
        
        # Ichimoku Cloud
        ichimoku_result = self.calculate_ichimoku(df)
        for col, values in ichimoku_result.items():
            df[col] = values
        
        # Volume indicators
        if "volume" in df.columns:
            df["obv"] = talib.OBV(df["close"], df["volume"])
            df["ad"] = talib.AD(df["high"], df["low"], df["close"], df["volume"])
        
        return df
    
    def calculate_ichimoku(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Calculate Ichimoku Cloud indicators.
        
        Args:
            df: DataFrame with price data
        
        Returns:
            Dictionary with Ichimoku components
        """
        high_9 = df["high"].rolling(window=9).max()
        low_9 = df["low"].rolling(window=9).min()
        tenkan = (high_9 + low_9) / 2
        
        high_26 = df["high"].rolling(window=26).max()
        low_26 = df["low"].rolling(window=26).min()
        kijun = (high_26 + low_26) / 2
        
        senkou_a = (tenkan + kijun) / 2
        senkou_a_shift = senkou_a.shift(26)
        
        high_52 = df["high"].rolling(window=52).max()
        low_52 = df["low"].rolling(window=52).min()
        senkou_b_shift = ((high_52 + low_52) / 2).shift(26)
        
        chikou = df["close"].shift(-26)
        
        return {
            "tenkan": tenkan.values,
            "kijun": kijun.values,
            "senkou_a": senkou_a_shift.values,
            "senkou_b": senkou_b_shift.values,
            "chikou": chikou.values,
        }
    
    def detect_support_resistance(self, df: pd.DataFrame, lookback: int = 20) -> Dict[str, float]:
        """Detect support and resistance levels using pivot points.
        
        Args:
            df: DataFrame with price data
            lookback: Number of bars to look back
        
        Returns:
            Dictionary with support/resistance levels
        """
        if len(df) < lookback:
            return {}
        
        recent = df.tail(lookback)
        
        # Pivot Point calculation
        pivot = (recent["high"].max() + recent["low"].min() + recent["close"].iloc[-1]) / 3
        
        resistance_1 = (2 * pivot) - recent["low"].min()
        support_1 = (2 * pivot) - recent["high"].max()
        
        resistance_2 = pivot + (recent["high"].max() - recent["low"].min())
        support_2 = pivot - (recent["high"].max() - recent["low"].min())
        
        return {
            "pivot": pivot,
            "resistance_1": resistance_1,
            "resistance_2": resistance_2,
            "support_1": support_1,
            "support_2": support_2,
            "support": support_1,  # Nearest support
            "resistance": resistance_1,  # Nearest resistance
        }
    
    def detect_candlestick_patterns(self, df: pd.DataFrame) -> Dict[str, bool]:
        """Detect common candlestick patterns.
        
        Args:
            df: DataFrame with OHLCV data
        
        Returns:
            Dictionary of detected patterns
        """
        if len(df) < 2:
            return {}
        
        last = df.iloc[-1]
        prev = df.iloc[-2]
        
        patterns = {}
        
        # Engulfing pattern
        patterns["engulfing_bull"] = (
            prev["close"] < prev["open"] and  # Previous bearish
            last["open"] < prev["close"] and  # Current opens below previous close
            last["close"] > prev["open"]  # Current closes above previous open
        )
        
        patterns["engulfing_bear"] = (
            prev["close"] > prev["open"] and  # Previous bullish
            last["open"] > prev["close"] and  # Current opens above previous close
            last["close"] < prev["open"]  # Current closes below previous open
        )
        
        # Doji pattern
        wick_size = max(last["high"] - last["close"], last["open"] - last["low"])
        body_size = abs(last["close"] - last["open"])
        patterns["doji"] = body_size < wick_size * 0.1 and wick_size > body_size * 5
        
        # Pin bar pattern (upper wick)
        upper_wick = last["high"] - max(last["open"], last["close"])
        lower_wick = min(last["open"], last["close"]) - last["low"]
        body = abs(last["close"] - last["open"])
        patterns["pin_bar_up"] = upper_wick > body * 2 and lower_wick < body * 0.5
        patterns["pin_bar_down"] = lower_wick > body * 2 and upper_wick < body * 0.5
        
        # Hammer (bullish at support)
        patterns["hammer"] = (
            lower_wick > body * 2 and
            upper_wick < body * 0.5 and
            last["close"] > last["open"]  # Bullish close
        )
        
        # Shooting star (bearish at resistance)
        patterns["shooting_star"] = (
            upper_wick > body * 2 and
            lower_wick < body * 0.5 and
            last["close"] < last["open"]  # Bearish close
        )
        
        # Harami pattern
        patterns["harami_bull"] = (
            prev["close"] < prev["open"] and  # Bearish candle
            last["low"] > prev["close"] and
            last["high"] < prev["open"] and
            last["close"] > last["open"]  # Bullish candle inside
        )
        
        patterns["harami_bear"] = (
            prev["close"] > prev["open"] and  # Bullish candle
            last["low"] > prev["close"] and
            last["high"] < prev["open"] and
            last["close"] < last["open"]  # Bearish candle inside
        )
        
        return patterns
    
    def get_trend(self, df: pd.DataFrame) -> str:
        """Determine current trend based on EMA positions.
        
        Args:
            df: DataFrame with EMA indicators already calculated
        
        Returns:
            'uptrend', 'downtrend', or 'sideways'
        """
        if len(df) < 1:
            return 'sideways'
        
        last = df.iloc[-1]
        
        # Check if all EMAs are in order
        ema_9 = last.get("ema_9")
        ema_21 = last.get("ema_21")
        ema_50 = last.get("ema_50")
        ema_200 = last.get("ema_200")
        
        if pd.isna([ema_9, ema_21, ema_50, ema_200]).any():
            return 'sideways'
        
        if ema_9 > ema_21 > ema_50 > ema_200:
            return 'uptrend'
        elif ema_9 < ema_21 < ema_50 < ema_200:
            return 'downtrend'
        else:
            return 'sideways'
    
    def is_market_regime_trending(self, df: pd.DataFrame, threshold: float = 25) -> bool:
        """Check if market is in trending regime using ADX.
        
        Args:
            df: DataFrame with ADX indicator
            threshold: ADX threshold for trending (default 25)
        
        Returns:
            True if ADX > threshold (trending), False if ranging
        """
        if len(df) < 1 or "adx" not in df.columns:
            return False
        
        adx = df.iloc[-1].get("adx")
        return adx > threshold if pd.notna(adx) else False
    
    def calculate_rsi_divergence(self, df: pd.DataFrame, lookback: int = 14) -> Dict[str, bool]:
        """Detect RSI divergences.
        
        Args:
            df: DataFrame with RSI indicator
            lookback: Bars to look back
        
        Returns:
            Dictionary with bullish/bearish divergence flags
        """
        if len(df) < lookback + 1 or "rsi" not in df.columns:
            return {"bullish_divergence": False, "bearish_divergence": False}
        
        recent_df = df.tail(lookback + 1)
        
        # Bullish divergence: price makes lower low, RSI makes higher low
        bullish_div = (
            recent_df["low"].iloc[-1] < recent_df["low"].iloc[0] and
            recent_df["rsi"].iloc[-1] > recent_df["rsi"].iloc[0]
        )
        
        # Bearish divergence: price makes higher high, RSI makes lower high
        bearish_div = (
            recent_df["high"].iloc[-1] > recent_df["high"].iloc[0] and
            recent_df["rsi"].iloc[-1] < recent_df["rsi"].iloc[0]
        )
        
        return {
            "bullish_divergence": bullish_div,
            "bearish_divergence": bearish_div
        }
    
    def calculate_macd_signal_strength(self, df: pd.DataFrame) -> float:
        """Calculate MACD signal strength (-1 to 1).
        
        Args:
            df: DataFrame with MACD indicators
        
        Returns:
            Signal strength: 1 (strong bullish) to -1 (strong bearish)
        """
        if len(df) < 1 or "macd" not in df.columns:
            return 0
        
        last = df.iloc[-1]
        macd = last.get("macd")
        macd_signal = last.get("macd_signal")
        macd_hist = last.get("macd_hist")
        
        if pd.isna([macd, macd_signal, macd_hist]).any():
            return 0
        
        if macd > macd_signal and macd_hist > 0:
            return min(1.0, macd_hist / (abs(macd) + 0.0001))
        elif macd < macd_signal and macd_hist < 0:
            return max(-1.0, macd_hist / (abs(macd) + 0.0001))
        else:
            return 0
    
    def calculate_bb_squeeze(self, df: pd.DataFrame) -> float:
        """Calculate Bollinger Band squeeze level (0 to 1).
        
        Args:
            df: DataFrame with Bollinger Bands
        
        Returns:
            Squeeze level: 0 (very wide) to 1 (very narrow/squeeze)
        """
        if len(df) < 20 or "bb_width" not in df.columns:
            return 0.5
        
        recent_widths = df["bb_width"].tail(20)
        current_width = df.iloc[-1]["bb_width"]
        
        if pd.isna(current_width):
            return 0.5
        
        min_width = recent_widths.min()
        max_width = recent_widths.max()
        
        if max_width == min_width:
            return 0.5
        
        squeeze = (current_width - min_width) / (max_width - min_width)
        return min(1.0, max(0.0, squeeze))
    
    def get_support_resistance_proximity(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate distance to nearest support/resistance.
        
        Args:
            df: DataFrame with price data
        
        Returns:
            Dictionary with distances in pips and percentages
        """
        if len(df) < 1:
            return {}
        
        sr_levels = self.detect_support_resistance(df)
        current_price = df.iloc[-1]["close"]
        
        if not sr_levels:
            return {}
        
        return {
            "distance_to_support_pips": (current_price - sr_levels.get("support", current_price)) * 10000,
            "distance_to_resistance_pips": (sr_levels.get("resistance", current_price) - current_price) * 10000,
            "distance_to_support_pct": ((current_price - sr_levels.get("support", current_price)) / current_price) * 100,
            "distance_to_resistance_pct": ((sr_levels.get("resistance", current_price) - current_price) / current_price) * 100,
        }
