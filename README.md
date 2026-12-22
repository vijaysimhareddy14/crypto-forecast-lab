# Crypto forecast lab

**Live demo:** https://crypto-forecast-lab.vercel.app/

A small web app that pulls live daily crypto prices (CoinGecko, with Binance as backup), trains an **LSTM or GRU in the browser** with TensorFlow.js, and checks it honestly:

- Trains on log returns, scaled with training-period statistics only (no leakage).
- Tests on the last 14 days the model never saw, one step ahead.
- Compares model error with a "tomorrow equals today" baseline and reports whether it won.
- Forecasts 7 days with a one-standard-deviation volatility band.

Daily crypto prices are close to a random walk, so the model often loses to the baseline. The app shows that result instead of hiding it.

Stack: plain HTML, CSS and JavaScript, TensorFlow.js 4.22. No build step and no backend. Related project: [crypto_price_prediction](https://github.com/vijaysimhareddy14/crypto_price_prediction) (LSTM/GRU with sentiment features).

Run locally: open index.html in a browser, or serve the folder with any static server.

Not financial advice.
