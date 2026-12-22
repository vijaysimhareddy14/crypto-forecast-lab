(function (root) {
  "use strict";
  var WINDOW = 14, HOLD = 14, HORIZON = 7;

  function logReturns(p) { var r = []; for (var i = 1; i < p.length; i++) r.push(Math.log(p[i] / p[i - 1])); return r; }
  function mean(a) { return a.reduce(function (s, x) { return s + x; }, 0) / a.length; }
  function std(a) { var m = mean(a); return Math.sqrt(mean(a.map(function (x) { return (x - m) * (x - m); }))) || 1e-9; }
  function windows(z, w) {
    var X = [], Y = [];
    for (var i = w; i < z.length; i++) { X.push(z.slice(i - w, i)); Y.push(z[i]); }
    return { X: X, Y: Y };
  }

  function buildModel(tf, type) {
    var m = tf.sequential();
    var cfg = { units: 8, inputShape: [WINDOW, 1] };
    m.add(type === "gru" ? tf.layers.gru(cfg) : tf.layers.lstm(cfg));
    m.add(tf.layers.dense({ units: 1 }));
    m.compile({ optimizer: tf.train.adam(0.01), loss: "meanSquaredError" });
    return m;
  }

  function predictOne(tf, model, win) {
    return tf.tidy(function () {
      return model.predict(tf.tensor3d([win.map(function (v) { return [v]; })])).dataSync()[0];
    });
  }

  // prices: daily closes. Returns everything the UI needs.
  async function run(tf, prices, type, epochs, onEpoch) {
    var r = logReturns(prices);
    var n = r.length, nTrain = n - HOLD;
    var trainR = r.slice(0, nTrain);
    var mu = mean(trainR), sd = std(trainR);
    var z = r.map(function (v) { return (v - mu) / sd; });

    var w = windows(z.slice(0, nTrain), WINDOW);
    var xs = tf.tensor3d(w.X.map(function (row) { return row.map(function (v) { return [v]; }); }));
    var ys = tf.tensor2d(w.Y, [w.Y.length, 1]);
    var model = buildModel(tf, type);
    await model.fit(xs, ys, {
      epochs: epochs, batchSize: 16, shuffle: true, verbose: 0,
      callbacks: { onEpochEnd: function (e, logs) { if (onEpoch) onEpoch(e + 1, logs.loss); } }
    });
    xs.dispose(); ys.dispose();

    // One-step-ahead backtest on the held-out last HOLD days (model never trained on them).
    var bt = [], maeM = 0, maeN = 0, hits = 0;
    for (var i = nTrain; i < n; i++) {
      var zhat = predictOne(tf, model, z.slice(i - WINDOW, i));
      var rhat = zhat * sd + mu;
      var pred = prices[i] * Math.exp(rhat), actual = prices[i + 1], naive = prices[i];
      maeM += Math.abs(pred - actual); maeN += Math.abs(naive - actual);
      if ((rhat >= 0) === (r[i] >= 0)) hits++;
      bt.push({ idx: i + 1, pred: pred, actual: actual });
    }
    maeM /= HOLD; maeN /= HOLD;

    // Recursive 7-day forecast from the latest window.
    var win = z.slice(n - WINDOW), p = prices[prices.length - 1], fc = [];
    for (var h = 1; h <= HORIZON; h++) {
      var zh = predictOne(tf, model, win);
      win = win.slice(1).concat([zh]);
      p = p * Math.exp(zh * sd + mu);
      var band = sd * Math.sqrt(h);
      fc.push({ price: p, lo: p * Math.exp(-band), hi: p * Math.exp(band) });
    }
    model.dispose();
    return { backtest: bt, maeModel: maeM, maeNaive: maeN, direction: hits / HOLD, forecast: fc, sigma: sd };
  }

  var api = { run: run, logReturns: logReturns, windows: windows, WINDOW: WINDOW, HOLD: HOLD, HORIZON: HORIZON };
  if (typeof module !== "undefined") module.exports = api; else root.CF = api;
})(typeof window !== "undefined" ? window : this);
