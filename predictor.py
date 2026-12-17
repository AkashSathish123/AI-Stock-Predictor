import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ticker', default='AAPL')
    p.add_argument('--demo', action='store_true')
    a=p.parse_args()
    if a.demo:
        rng=np.random.default_rng(42)
        close=pd.Series(100*np.exp(np.cumsum(rng.normal(.0004,.015,1000))), index=pd.bdate_range('2022-01-03',periods=1000))
    else:
        import yfinance as yf
        close=yf.download(a.ticker,period='5y',auto_adjust=True,progress=False)['Close'].squeeze().dropna()
    d=pd.DataFrame({'close':close})
    r=close.pct_change()
    for n in [1,5,10,20]:
        d[f'return_{n}']=close.pct_change(n)
    for n in [5,20,50]:
        d[f'ma_ratio_{n}']=close/close.rolling(n).mean()-1
    d['volatility']=r.rolling(20).std()
    d['target']=close.shift(-1)/close-1
    features=[c for c in d if c not in ['close','target']]
    latest=d.dropna(subset=features).iloc[[-1]]
    d=d.dropna(); split=int(len(d)*.8)
    train,test=d.iloc[:split-1],d.iloc[split:]
    model=RandomForestRegressor(n_estimators=200,min_samples_leaf=10,random_state=42,n_jobs=-1)
    model.fit(train[features],train.target)
    pred=model.predict(test[features]); actual=test.close*(1+test.target); forecast=test.close*(1+pred)
    out=Path('outputs'); out.mkdir(exist_ok=True)
    label='Synthetic demo' if a.demo else a.ticker.upper()
    metrics=f'{label}\nTest observations: {len(test)}\nModel MAE: {mean_absolute_error(actual,forecast):.3f}\nBaseline MAE: {mean_absolute_error(actual,test.close):.3f}\nModel RMSE: {np.sqrt(mean_squared_error(actual,forecast)):.3f}\nDirection accuracy: {np.mean(np.sign(pred)==np.sign(test.target)):.1%}\nNext-session estimate: {latest.close.iloc[0]*(1+model.predict(latest[features])[0]):.2f}\n'
    print(metrics); (out/'metrics.txt').write_text(metrics)
    dates=close.index[close.index.get_indexer(test.index)+1]
    fig,ax=plt.subplots(figsize=(10,5)); ax.plot(dates,actual.values,label='Actual'); ax.plot(dates,forecast.values,label='Predicted',alpha=.8); ax.set(title=f'{label} | Next-session price estimates',ylabel='Price (USD)'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/'predictions.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); pd.Series(model.feature_importances_,index=features).sort_values().plot.barh(ax=ax); ax.set(title=f'{label} | Random forest feature importance',xlabel='Impurity-based importance'); fig.tight_layout(); fig.savefig(out/'feature_importance.png',dpi=160); plt.close(fig)
    pd.DataFrame({'actual':actual.values,'predicted':forecast.values,'baseline':test.close.values},index=dates).to_csv(out/'predictions.csv',index_label='target_date')
if __name__=='__main__': main()
