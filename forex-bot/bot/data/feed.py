"""OANDA forex data feed module."""

import asyncio
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import aiohttp
import pandas as pd
from v20.context import Context
from v20.request import Request
from v20.response import Response
import logging

from config.loader import get_config
from bot.data.models import Candle, get_db_manager

logger = logging.getLogger(__name__)


class OANDADataFeed:
    """Fetches forex data from OANDA API."""
    
    VALID_TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W", "M"]
    OANDA_TIMEFRAME_MAP = {
        "M1": "M1",
        "M5": "M5",
        "M15": "M15",
        "M30": "M30",
        "H1": "H1",
        "H4": "H4",
        "D1": "D1",
        "W": "W",
        "M": "M"
    }
    
    def __init__(self):
        """Initialize OANDA connection."""
        self.config = get_config()
        self.account_id = self.config.get("apis.oanda.account_id")
        self.api_key = self.config.get("apis.oanda.api_key")
        self.environment = self.config.get("apis.oanda.environment", "practice")
        
        # Validate credentials
        if not self.account_id or not self.api_key:
            raise ValueError("OANDA_ACCOUNT_ID and OANDA_API_KEY environment variables not set")
        
        # Create v20 context
        self.ctx = Context(
            hostname="stream-fxpractice.oanda.com" if self.environment == "practice" else "stream-fxpractice.oanda.com",
            port=443,
            ssl=True,
            token=self.api_key
        )
        
        self.base_url = self.config.get("apis.oanda.base_url")
        self.db_manager = get_db_manager()
        self.session = None
        self.pairs = self.config.get("pairs", [])
    
    async def connect(self):
        """Initialize async session."""
        self.session = aiohttp.ClientSession()
        logger.info("OANDA data feed connected")
    
    async def disconnect(self):
        """Close async session."""
        if self.session:
            await self.session.close()
        logger.info("OANDA data feed disconnected")
    
    def get_candles(
        self,
        pair: str,
        timeframe: str,
        count: int = 500,
        to_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Fetch candles for a pair/timeframe.
        
        Args:
            pair: Currency pair (e.g., "EUR_USD")
            timeframe: Timeframe (M1, M5, M15, H1, H4, D1)
            count: Number of candles to fetch
            to_time: End time for fetching (default: now)
        
        Returns:
            DataFrame with OHLCV data
        """
        if timeframe not in self.VALID_TIMEFRAMES:
            raise ValueError(f"Invalid timeframe: {timeframe}. Valid: {self.VALID_TIMEFRAMES}")
        
        params = {
            "instrument": pair,
            "granularity": self.OANDA_TIMEFRAME_MAP[timeframe],
            "count": count,
            "price": "MBA"  # Include bid/ask prices
        }
        
        if to_time:
            params["to"] = to_time.isoformat()
        
        try:
            request = Request("GET", f"/v3/instruments/{pair}/candles", params=params)
            response = self.ctx.request(request)
            
            if response.status != 200:
                logger.error(f"Failed to fetch candles for {pair}: {response.body}")
                return pd.DataFrame()
            
            candles_data = response.body["candles"]
            df_data = []
            
            for candle in candles_data:
                if candle["complete"]:
                    df_data.append({
                        "timestamp": datetime.fromisoformat(candle["time"].replace("Z", "+00:00")),
                        "open": float(candle["mid"]["o"]),
                        "high": float(candle["mid"]["h"]),
                        "low": float(candle["mid"]["l"]),
                        "close": float(candle["mid"]["c"]),
                        "volume": candle["volume"],
                        "bid_close": float(candle["bid"]["c"]),
                        "ask_close": float(candle["ask"]["c"]),
                    })
            
            df = pd.DataFrame(df_data)
            if not df.empty:
                df = df.sort_values("timestamp").reset_index(drop=True)
                logger.info(f"Fetched {len(df)} candles for {pair} {timeframe}")
            
            return df
        
        except Exception as e:
            logger.error(f"Error fetching candles for {pair}: {str(e)}")
            return pd.DataFrame()
    
    def fetch_and_store_candles(
        self,
        pair: str,
        timeframe: str,
        count: int = 500
    ) -> int:
        """Fetch candles and store them in database.
        
        Args:
            pair: Currency pair
            timeframe: Timeframe
            count: Number of candles to fetch
        
        Returns:
            Number of candles stored
        """
        df = self.get_candles(pair, timeframe, count)
        
        if df.empty:
            return 0
        
        # Get database session
        db_session = self.db_manager.get_session()
        stored_count = 0
        
        try:
            for _, row in df.iterrows():
                # Check if candle already exists
                existing = db_session.query(Candle).filter(
                    Candle.pair == pair,
                    Candle.timeframe == timeframe,
                    Candle.timestamp == row["timestamp"]
                ).first()
                
                if not existing:
                    candle = Candle(
                        pair=pair,
                        timeframe=timeframe,
                        timestamp=row["timestamp"],
                        open_price=row["open"],
                        high=row["high"],
                        low=row["low"],
                        close=row["close"],
                        volume=row["volume"],
                        bid_close=row.get("bid_close"),
                        ask_close=row.get("ask_close"),
                        mid_price=(row["high"] + row["low"]) / 2
                    )
                    db_session.add(candle)
                    stored_count += 1
            
            db_session.commit()
            logger.info(f"Stored {stored_count} new candles for {pair} {timeframe}")
        
        except Exception as e:
            db_session.rollback()
            logger.error(f"Error storing candles: {str(e)}")
        
        finally:
            db_session.close()
        
        return stored_count
    
    def get_stored_candles(
        self,
        pair: str,
        timeframe: str,
        limit: int = 500
    ) -> pd.DataFrame:
        """Get candles from local database.
        
        Args:
            pair: Currency pair
            timeframe: Timeframe
            limit: Maximum number of candles to retrieve
        
        Returns:
            DataFrame with candles
        """
        db_session = self.db_manager.get_session()
        
        try:
            candles = db_session.query(Candle).filter(
                Candle.pair == pair,
                Candle.timeframe == timeframe
            ).order_by(Candle.timestamp.desc()).limit(limit).all()
            
            data = []
            for candle in reversed(candles):  # Reverse to get chronological order
                data.append({
                    "timestamp": candle.timestamp,
                    "open": candle.open_price,
                    "high": candle.high,
                    "low": candle.low,
                    "close": candle.close,
                    "volume": candle.volume,
                    "bid_close": candle.bid_close,
                    "ask_close": candle.ask_close,
                })
            
            df = pd.DataFrame(data)
            return df
        
        finally:
            db_session.close()
    
    async def stream_prices(self, pairs: Optional[List[str]] = None):
        """Stream live tick prices via WebSocket.
        
        Args:
            pairs: List of currency pairs to stream
        
        Yields:
            Price update dictionaries
        """
        if not pairs:
            pairs = self.pairs
        
        instruments = ",".join(pairs)
        url = f"{self.base_url}/v3/accounts/{self.account_id}/pricing/stream"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept-Datetime-Format": "UNIX"
        }
        
        params = {
            "instruments": instruments,
        }
        
        try:
            async with self.session.get(url, headers=headers, params=params, timeout=None) as response:
                if response.status != 200:
                    logger.error(f"Failed to connect to price stream: {response.status}")
                    return
                
                async for line in response.content:
                    if line:
                        try:
                            data = json.loads(line.decode('utf-8'))
                            yield data
                        except json.JSONDecodeError:
                            continue
        
        except asyncio.CancelledError:
            logger.info("Price stream cancelled")
        except Exception as e:
            logger.error(f"Error in price stream: {str(e)}")
    
    def get_historical_data(
        self,
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "D1"
    ) -> Dict[str, pd.DataFrame]:
        """Get historical data for backtesting.
        
        Args:
            start_date: Start date
            end_date: End date
            timeframe: Timeframe
        
        Returns:
            Dictionary of pair -> DataFrame
        """
        result = {}
        current_date = start_date
        
        while current_date < end_date:
            for pair in self.pairs:
                df = self.get_candles(
                    pair=pair,
                    timeframe=timeframe,
                    count=500,
                    to_time=current_date
                )
                
                if pair not in result:
                    result[pair] = df
                else:
                    result[pair] = pd.concat([result[pair], df]).drop_duplicates().reset_index(drop=True)
            
            # Move to next batch
            if timeframe == "D1":
                current_date += timedelta(days=500)
            elif timeframe == "H1":
                current_date += timedelta(hours=500)
            else:
                current_date += timedelta(minutes=500)
        
        return result
    
    def fetch_account_summary(self) -> Dict:
        """Get account summary from OANDA.
        
        Returns:
            Account information dictionary
        """
        try:
            request = Request("GET", f"/v3/accounts/{self.account_id}/summary")
            response = self.ctx.request(request)
            
            if response.status == 200:
                account = response.body["account"]
                return {
                    "balance": float(account["balance"]),
                    "equity": float(account["balance"]),  # In practice mode
                    "used_margin": float(account.get("marginUsed", 0)),
                    "available_margin": float(account.get("marginAvailable", 0)),
                    "trade_count": len(account.get("openTradeCount", 0)),
                }
            else:
                logger.error(f"Failed to fetch account summary: {response.body}")
                return {}
        
        except Exception as e:
            logger.error(f"Error fetching account summary: {str(e)}")
            return {}
