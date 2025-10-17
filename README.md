# CryptoVol AI - Real-time Cryptocurrency Volatility Prediction

A comprehensive machine learning system for predicting cryptocurrency volatility using multi-modal deep learning models.

## Architecture

```
├── data_collection/     # Real-time data fetching modules
├── models/             # PyTorch ML models and architectures
├── training/           # Model training pipelines and scripts
├── api/                # FastAPI backend and endpoints
├── frontend/           # React dashboard
├── utils/              # Shared utilities and helpers
├── data/               # Data storage (CSV, parquet files)
├── logs/               # Application logs
└── tests/              # Unit and integration tests
```

## Features

- **Multi-modal LSTM Models**: Combines price data, sentiment analysis, and on-chain metrics
- **Real-time Data Collection**: Binance WebSocket, Twitter API, blockchain explorers
- **Attention Mechanisms**: Dynamic feature importance weighting
- **Production-ready API**: FastAPI with WebSocket support
- **Interactive Dashboard**: Real-time volatility visualization

## Quick Start

1. **Setup the project:**
```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

2. **Configure environment variables (optional for basic demo):**
```bash
cp config.env.example .env
# Edit .env with your API keys if you have them
```

3. **Test data collection:**
```bash
# For demonstration (works without API keys)
python mock_btc_collector.py

# For real Binance data (requires API access)
python simple_btc_collector.py
```

4. **Check generated data:**
```bash
ls data/binance/
# You should see CSV files with Bitcoin price data
```

## Project Structure

```
CryptoVol_AI/
├── data_collection/          # Data fetching modules
│   ├── base_collector.py     # Abstract base class
│   ├── binance_collector.py  # Binance API collector
│   └── __init__.py
├── models/                   # ML model architectures
├── training/                 # Training pipelines
├── api/                      # FastAPI backend
├── frontend/                 # React dashboard
├── utils/                    # Shared utilities
│   ├── config.py            # Configuration management
│   ├── logger.py            # Logging system
│   └── __init__.py
├── data/                     # Data storage
│   └── binance/             # Binance data files
├── logs/                     # Application logs
├── tests/                    # Unit tests
├── requirements.txt          # Python dependencies
├── mock_btc_collector.py     # Demo data collector
├── simple_btc_collector.py   # Real Binance collector
└── README.md
```

## Data Sources

- **Price Data**: Binance WebSocket API (OHLCV data)
- **Sentiment**: Twitter API for crypto influencer sentiment
- **On-chain**: Blockchain explorer APIs for transaction metrics

## Model Architecture

The system uses a multi-modal LSTM with attention mechanism:
- Price sequence LSTM (historical OHLCV)
- Sentiment LSTM (processed tweet embeddings)
- On-chain dense layer (blockchain metrics)
- Attention layer for feature weighting
- Multi-horizon predictions (1hr, 6hr, 24hr)
