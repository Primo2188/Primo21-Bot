"""Tests for data feed module."""

import pytest
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from bot.data.models import Candle, get_db_manager, DatabaseManager
from bot.data.feed import OANDADataFeed


class TestCandle:
    """Test Candle database model."""
    
    def test_candle_creation(self):
        """Test creating a Candle instance."""
        candle = Candle(
            pair="EUR/USD",
            timeframe="M5",
            timestamp=datetime(2024, 1, 1, 12, 0),
            open_price=1.0800,
            high=1.0850,
            low=1.0750,
            close=1.0825,
            volume=1000,
            mid_price=1.0800
        )
        
        assert candle.pair == "EUR/USD"
        assert candle.timeframe == "M5"
        assert candle.close == 1.0825
        assert candle.volume == 1000
    
    def test_candle_repr(self):
        """Test Candle string representation."""
        candle = Candle(
            pair="GBP/USD",
            timeframe="H1",
            timestamp=datetime(2024, 1, 1),
            open_price=1.25,
            high=1.26,
            low=1.24,
            close=1.2550,
            volume=5000
        )
        
        assert "GBP/USD" in repr(candle)
        assert "H1" in repr(candle)


class TestDatabaseManager:
    """Test database manager."""
    
    def test_db_manager_singleton(self):
        """Test that database manager is a singleton."""
        db1 = get_db_manager()
        db2 = get_db_manager()
        
        assert db1 is db2
    
    @patch('bot.data.models.get_config')
    def test_db_manager_initialization(self, mock_config):
        """Test database manager initialization."""
        mock_config_instance = Mock()
        mock_config_instance.get.side_effect = lambda key, default=None: {
            "data_feed.db_type": "sqlite",
            "data_feed.db_path": ":memory:",
        }.get(key, default)
        
        mock_config.return_value = mock_config_instance
        
        # Force reset singleton
        import bot.data.models
        bot.data.models.db_manager = None
        
        db = get_db_manager()
        assert db is not None


class TestOANDADataFeed:
    """Test OANDA data feed module."""
    
    @patch('bot.data.feed.get_config')
    @patch('bot.data.feed.Context')
    def setup_method(self, method, mock_context, mock_config):
        """Setup test fixtures."""
        # Mock config
        mock_config_instance = Mock()
        mock_config_instance.get.side_effect = lambda key, default=None: {
            "apis.oanda.account_id": "test_account",
            "apis.oanda.api_key": "test_key",
            "apis.oanda.environment": "practice",
            "apis.oanda.base_url": "https://stream-fxpractice.oanda.com",
            "pairs": ["EUR/USD", "GBP/USD"],
        }.get(key, default)
        
        mock_config.return_value = mock_config_instance
        
        # Mock context
        self.mock_ctx = Mock()
        mock_context.return_value = self.mock_ctx
        
        self.feed = OANDADataFeed()
    
    def test_valid_timeframes(self):
        """Test that valid timeframes are defined."""
        assert "M1" in self.feed.VALID_TIMEFRAMES
        assert "H1" in self.feed.VALID_TIMEFRAMES
        assert "D1" in self.feed.VALID_TIMEFRAMES
    
    def test_invalid_timeframe_raises_error(self):
        """Test that invalid timeframe raises error."""
        with pytest.raises(ValueError):
            self.feed.get_candles("EUR/USD", "X5", count=100)
    
    def test_get_candles_success(self):
        """Test successful candle fetch."""
        # Mock response
        mock_response = Mock()
        mock_response.status = 200
        mock_response.body = {
            "candles": [
                {
                    "complete": True,
                    "time": "2024-01-01T12:00:00Z",
                    "mid": {"o": "1.0800", "h": "1.0850", "l": "1.0750", "c": "1.0825"},
                    "bid": {"c": "1.0823"},
                    "ask": {"c": "1.0827"},
                    "volume": 1000
                },
                {
                    "complete": True,
                    "time": "2024-01-01T12:05:00Z",
                    "mid": {"o": "1.0825", "h": "1.0900", "l": "1.0800", "c": "1.0890"},
                    "bid": {"c": "1.0888"},
                    "ask": {"c": "1.0892"},
                    "volume": 1200
                }
            ]
        }
        
        self.feed.ctx.request = Mock(return_value=mock_response)
        
        df = self.feed.get_candles("EUR/USD", "M5", count=100)
        
        assert len(df) == 2
        assert df.iloc[0]["close"] == 1.0825
        assert df.iloc[1]["close"] == 1.0890
        assert all(col in df.columns for col in ["timestamp", "open", "high", "low", "close", "volume"])
    
    def test_get_candles_failure(self):
        """Test failed candle fetch."""
        mock_response = Mock()
        mock_response.status = 400
        mock_response.body = {"error": "Invalid request"}
        
        self.feed.ctx.request = Mock(return_value=mock_response)
        
        df = self.feed.get_candles("EUR/USD", "M5", count=100)
        
        assert df.empty
    
    def test_get_candles_with_timestamp(self):
        """Test candle fetch with specific timestamp."""
        mock_response = Mock()
        mock_response.status = 200
        mock_response.body = {"candles": []}
        
        self.feed.ctx.request = Mock(return_value=mock_response)
        
        to_time = datetime(2024, 1, 31, 12, 0)
        df = self.feed.get_candles("EUR/USD", "D1", count=100, to_time=to_time)
        
        # Verify request was made with correct parameters
        call_args = self.feed.ctx.request.call_args
        request_obj = call_args[0][0]
        assert "to" in request_obj.params
    
    @patch('bot.data.feed.get_db_manager')
    def test_fetch_and_store_candles(self, mock_db):
        """Test fetching and storing candles."""
        # Create sample data
        sample_df = pd.DataFrame({
            "timestamp": [datetime(2024, 1, 1, 12, 0), datetime(2024, 1, 1, 12, 5)],
            "open": [1.0800, 1.0825],
            "high": [1.0850, 1.0900],
            "low": [1.0750, 1.0800],
            "close": [1.0825, 1.0890],
            "volume": [1000, 1200],
            "bid_close": [1.0823, 1.0888],
            "ask_close": [1.0827, 1.0892],
        })
        
        # Mock database
        mock_db_instance = Mock()
        mock_db_session = Mock()
        mock_db_instance.get_session.return_value = mock_db_session
        mock_db.return_value = mock_db_instance
        
        # Patch get_candles to return sample data
        self.feed.get_candles = Mock(return_value=sample_df)
        
        # Mock query returns no existing candles
        mock_db_session.query.return_value.filter.return_value.first.return_value = None
        
        stored = self.feed.fetch_and_store_candles("EUR/USD", "M5", count=100)
        
        # Verify candles were added
        assert mock_db_session.add.call_count >= 2


class TestDataFeedIntegration:
    """Integration tests for data feed."""
    
    @patch('bot.data.feed.get_config')
    def test_get_stored_candles_empty(self, mock_config):
        """Test retrieving stored candles when none exist."""
        mock_config_instance = Mock()
        mock_config_instance.get.side_effect = lambda key, default=None: {
            "apis.oanda.account_id": "test",
            "apis.oanda.api_key": "test",
            "apis.oanda.environment": "practice",
            "pairs": []
        }.get(key, default)
        
        mock_config.return_value = mock_config_instance
        
        with patch('bot.data.feed.Context'):
            feed = OANDADataFeed()
            
            with patch('bot.data.feed.get_db_manager') as mock_db:
                mock_db_instance = Mock()
                mock_db_session = Mock()
                mock_db_instance.get_session.return_value = mock_db_session
                mock_db_session.query.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = []
                mock_db.return_value = mock_db_instance
                
                df = feed.get_stored_candles("EUR/USD", "M5")
                
                assert df.empty
    
    @patch('bot.data.feed.get_config')
    def test_account_summary_success(self, mock_config):
        """Test fetching account summary."""
        mock_config_instance = Mock()
        mock_config_instance.get.side_effect = lambda key, default=None: {
            "apis.oanda.account_id": "test_account",
            "apis.oanda.api_key": "test_key",
            "apis.oanda.environment": "practice",
            "pairs": []
        }.get(key, default)
        
        mock_config.return_value = mock_config_instance
        
        with patch('bot.data.feed.Context') as mock_context:
            mock_ctx = Mock()
            mock_context.return_value = mock_ctx
            
            # Mock successful response
            mock_response = Mock()
            mock_response.status = 200
            mock_response.body = {
                "account": {
                    "balance": "10000.00",
                    "marginUsed": "500.00",
                    "marginAvailable": "9500.00"
                }
            }
            
            mock_ctx.request.return_value = mock_response
            
            feed = OANDADataFeed()
            summary = feed.fetch_account_summary()
            
            assert summary.get("balance") == 10000.0
            assert summary.get("available_margin") == 9500.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
