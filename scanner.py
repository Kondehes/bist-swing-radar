import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf

BIST50 = [
    "AEFES","AKBNK","AKSEN","ALARK","ARCLK","ASELS","ASTOR","BIMAS","BRSAN","BTCIM",
    "CCOLA","CIMSA","CVKMD","CWENE","DOAS","DOHOL","EKGYO","ENJSA","ENKAI","EREGL",
    "FROTO","GARAN","GUBRF","HALKB","HEKTS","ISCTR","KCHOL","KONTR","KRDMD","MAVI",
    "MGROS","MIATK","OYAKC","PETKM","PGSUS","SAHOL","SASA","SISE","SOKM","TAVHL",
    "TCELL","THYAO","TKFEN","TOASO","TSKB","TTKOM","TUPRS","ULKER","VAKBN","YKBNK"
]

def rsi_hesapla(close, periyot=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/periyot, min_periods=periyot, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/periyot, min_periods=periyot, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

def analiz_et(kod, df):
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 60:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float)

    fiyat = float(close.iloc[-1])
    onceki = float(close.iloc[-2])
    degisim = ((fiyat - onceki) / onceki) * 100 if onceki else 0.0

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1]) if len(close) >= 200 else ema50

    rsi_s = rsi_hesapla(close, 14)
    rsi = float(rsi_s.iloc[-1])

    ema12_s = close.ewm(span=12, adjust=False).mean()
    ema26_s = close.ewm(span=26, adjust=False).mean()
    macd_s = ema12_s - ema26_s
    sig_s = macd_s.ewm(span=9, adjust=False).mean()
    macd = float(macd_s.iloc[-1])
    sig = float(sig_s.iloc[-1])
    hist = macd - sig
    prev_hist = float(macd_s.iloc[-2] - sig_s.iloc[-2])

    ort_hacim = float(vol.tail(20).mean())
    hacim_oran = float(vol.iloc[-1]) / ort_hacim if ort_hacim > 0 else 1.0

    # Son 60 is gunu Fibonacci destek/direnc
    h60 = float(high.tail(60).max())
    l60 = float(low.tail(60).min())
    fark = h60 - l60
    fibo_382 = h60 - fark * 0.382
    fibo_500 = h60 - fark * 0.500
    fibo_618 = h60 - fark * 0.618

    skor = 40
    sinyaller = []

    if fiyat > ema20:
        skor += 10
    if ema20 > ema50:
        skor += 12
        sinyaller.append("EMA20>50")
    if fiyat > ema200:
        skor += 10
        sinyaller.append("EMA200 Üstü")
    else:
        skor -= 8

    macd_al = False
    if hist > 0 and prev_hist <= 0:
        skor += 16
        macd_al = True
        sinyaller.append("MACD Kesişim Al")
    elif hist > 0 and hist > prev_hist:
        skor += 8
        macd_al = True
        sinyaller.append("MACD Pozitif")
    elif hist < 0 and hist < prev_hist:
        skor -= 8

    rsi_dip = False
    if rsi <= 38:
        skor += 10
        rsi_dip = True
        sinyaller.append("RSI Dip Bölge")
    elif 45 <= rsi <= 65:
        skor += 8
    elif rsi >= 75:
        skor -= 10
        sinyaller.append("RSI Aşırı Alım")

    hacim_pat = False
    if hacim_oran >= 1.5 and degisim > 0:
        skor += 12
        hacim_pat = True
        sinyaller.append("Hacim Patlaması")
    elif hacim_oran >= 1.25 and degisim > 0:
        skor += 5

    # Fibo 0.500 - 0.618 destek bolgesine yakinlik (%3 bandi)
    if fark > 0 and (abs(fiyat - fibo_618) / fiyat <= 0.03 or abs(fiyat - fibo_500) / fiyat <= 0.03):
        skor += 6
        sinyaller.append("Fibo Destek")

    skor = max(0, min(100, int(round(skor))))
    trend = "Yükseliş" if (fiyat > ema20 and ema20 > ema50) else ("Toparlanma" if fiyat > ema20 else "Düşüş / Baskı")

    return {
        "kod": kod,
        "fiyat": round(fiyat, 2),
        "degisim": round(degisim, 2),
        "skor": skor,
        "trend": trend,
        "rsi": round(rsi, 1),
        "macd": round(macd, 3),
        "macd_sig": round(sig, 3),
        "macd_al": macd_al,
        "rsi_dip": rsi_dip,
        "hacim_pat": hacim_pat,
        "hacim_oran": round(hacim_oran, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "fibo": {
            "h60": round(h60, 2),
            "l60": round(l60, 2),
            "f382": round(fibo_382, 2),
            "f500": round(fibo_500, 2),
            "f618": round(fibo_618, 2)
        },
        "sinyaller": sinyaller[:4]
    }

def main():
    semboller = [k + ".IS" for k in BIST50]
    ham = yf.download(semboller, period="1y", interval="1d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
    sonuclar = []

    for kod in BIST50:
        sym = kod + ".IS"
        try:
            if isinstance(ham.columns, pd.MultiIndex) and sym in ham.columns.get_level_values(0):
                df = ham[sym]
            else:
                df = yf.Ticker(sym).history(period="1y", interval="1d")
            item = analiz_et(kod, df)
            if item:
                sonuclar.append(item)
        except Exception as e:
            print(f"HATA {kod}: {e}")

    sonuclar.sort(key=lambda x: (-x["skor"], -x["degisim"]))
    tr_saat = datetime.now(timezone(timedelta(hours=3))).strftime("%d.%m.%Y %H:%M")

    cikti = {
        "guncelleme": tr_saat,
        "toplam": len(sonuclar),
        "hisseler": sonuclar
    }
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(cikti, f, ensure_ascii=False, indent=2)
    print(f"TAMAMLANDI: {len(sonuclar)}/50 hisse tarandi ({tr_saat})")

if __name__ == "__main__":
    main()
