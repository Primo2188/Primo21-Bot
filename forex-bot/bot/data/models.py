"""SQLAlchemy database models for storing OHLCV candles and trades."""

from datetime import datetime
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from config.loader import get_config

Base = declarative_base()


class Candle(Base):
    """OHLCV candlestick data."""
    
    __tablename__ = "candles"
    
    id = Column(Integer, primary_key=True)
    pair = Column(String(10), nullable=False, index=True)
    timeframe = Column(String(5), nullable=False, index=True)  # M1, M5, M15, H1, H4, D1
    timestamp = Column(DateTime, nullable=False, unique=True, index=True)
    
    open_price = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    
    # Calculated fields
    mid_price = Column(Float)
    bid_close = Column(Float)
    ask_close = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        Index("ix_pair_timeframe_timestamp", "pair", "timeframe", "timestamp"),
    )
    
    def __repr__(self):
        return f"<Candle {self.pair} {self.timeframe} {self.timestamp}>"


class Trade(Base):
    """Executed trades log."""
    
    __tablename__ = "trades"
    
    id = Column(Integer, primary_key=True)
    pair = Column(String(10), nullable=False, index=True)
    strategy = Column(String(50), nullable=False, index=True)
    
    # Trade details
    entry_time = Column(DateTime, nullable=False)
    entry_price = Column(Float, nullable=False)
    entry_signal_strength = Column(Float)  # Confidence score 0-1
    
    exit_time = Column(DateTime)
    exit_price = Column(Float)
    exit_reason = Column(String(100))  # tp_hit, sl_hit, manual, timeout, etc.
    
    position_size = Column(Float, nullable=False)
    direction = Column(String(4), nullable=False)  # BUY or SELL
    
    # Risk/Reward
    risk_amount = Column(Float, nullable=False)
    reward_amount = Column(Float)
    r_multiple = Column(Float)  # Reward/Risk ratio
    
    # Outcome
    pnl = Column(Float)
    pnl_percent = Column(Float)
    status = Column(String(20), nullable=False)  # open, closed, cancelled
    
    # Indicators at entry
    indicators_at_entry = Column(String(500))  # JSON string of indicators
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    closed_at = Column(DateTime)
    
    def __repr__(self):
        return f"<Trade {self.pair} {self.direction} {self.entry_time}>"


class EconomicEvent(Base):
    """Economic calendar events."""
    
    __tablename__ = "economic_events"
    
    id = Column(Integer, primary_key=True)
    event_name = Column(String(100), nullable=False, index=True)
    country = Column(String(10), nullable=False, index=True)
    
    event_time = Column(DateTime, nullable=False, unique=True, index=True)
    impact = Column(String(10), nullable=False)  # high, medium, low
    
    forecast = Column(Float)
    previous = Column(Float)
    actual = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<EconomicEvent {self.event_name} {self.event_time}>"


class ModelCheckpoint(Base):
    """ML model version checkpoints."""
    
    __tablename__ = "model_checkpoints"
    
    id = Column(Integer, primary_key=True)
    model_version = Column(String(20), nullable=False, unique=True, index=True)
    model_type = Column(String(50), nullable=False)  # ensemble, xgboost, etc.
    
    created_at = Column(DateTime, default=datetime.utcnow)
    trades_trained_on = Column(Integer, nullable=False)
    
    performance_metrics = Column(String(500))  # JSON string
    win_rate = Column(Float)
    sharpe_ratio = Column(Float)
    max_drawdown = Column(Float)
    
    file_path = Column(String(200), nullable=False)
    
    def __repr__(self):
        return f"<ModelCheckpoint {self.model_version}>"


class DatabaseManager:
    """Central database management."""
    
    def __init__(self):
        """Initialize database connection."""
        config = get_config()
        db_type = config.get("data_feed.db_type", "sqlite")
        
        if db_type == "sqlite":
            db_path = config.get("data_feed.db_path", "data/forex_data.db")
            # Create data directory if it doesn't exist
            from pathlib import Path
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        elif db_type == "postgresql":
            # PostgreSQL connection
            db_user = config.get("apis.postgres.user")
            db_pass = config.get("apis.postgres.password")
            db_host = config.get("apis.postgres.host", "localhost")
            db_port = config.get("apis.postgres.port", 5432)
            db_name = config.get("apis.postgres.db_name", "forex_bot")
            self.engine = create_engine(
                f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
            )
        else:
            raise ValueError(f"Unsupported database type: {db_type}")
        
        # Create all tables
        Base.metadata.create_all(self.engine)
        
        # Create session factory
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    def get_session(self):
        """Get a new database session."""
        return self.SessionLocal()
    
    def close(self):
        """Close database connection."""
        self.engine.dispose()


# Global database manager instance
db_manager = None


def get_db_manager():
    """Get or create global database manager."""
    global db_manager
    if db_manager is None:
        db_manager = DatabaseManager()
    return db_manager
