# Detta stycke importerar de modeller som används i koden:
import numpy as np
import pandas as pd                  
import matplotlib.pyplot as plt
from arch import arch_model
from arch.bootstrap import MCS

#Ändrar storlek på figurers font size
plt.rcParams.update({"font.size": 18})

#Detta stycke läser in datan från filen omxs30.csv och väljer ut datan 
#2010-01-01 till 2025-12-31:
data = pd.read_csv("omxs30.csv") 
data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date")                                                     
data = data[(data["date"] >= "2010-01-01") & (data["date"] <= "2025-12-31")]
data = data.reset_index(drop=True)


# Här räknas daglig Logavkstningen ut för varje obersvation:
data["avkastning"] = 100 * np.log(data["close"] / data["close"].shift(1))


#I detta stycke räknas den faktiska volaliteten ut i tre delar.
#Först termen för natten
#Sedan termen för Garman och Klass
#Sista raden skapar summan av dessa och sparar:

#natterm
natt = 100 * np.log(data["open"] / data["close"].shift(1))

#Garman Klass termer
hog_lag = 100 * np.log(data["high"] / data["low"])
stang_oppn = 100 * np.log(data["close"] / data["open"])

#Summa/faktiska volatilitet, sparas som faktisk
data["faktisk"] = natt**2 + 0.5 * hog_lag**2 - (2 * np.log(2) - 1) * stang_oppn**2

#Plottar den faktiska volatiliteten över hela perioden
plt.figure(figsize=(11, 4))
plt.plot(data["date"], np.sqrt(252 * data["faktisk"]), color="black", lw=0.6)
plt.ylabel("Årlig volatilitet (%)")
plt.title("Faktisk volatilitet för OMXS30")
plt.tight_layout()
plt.savefig("faktisk_volatilitet.png", dpi=200)
plt.show()

# Detta stycke sorterar bort ologisk data från datafilen:
data = data[(data[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
data["high"] = data[["high", "open", "close"]].max(axis=1)
data["low"]  = data[["low",  "open", "close"]].min(axis=1)

# Uteslut bara dagar utan rörelse under dagen
fel = data["high"] == data["low"]
data.loc[fel, "faktisk"] = np.nan

#Denna raden ser till att ingen NaN värde kommer med i den slutgiltliga datan
data = data.dropna(subset=["avkastning"]).reset_index(drop=True)

#Detta avsnitt av kod gör en datadriven analys om volatiliteten 
# för att avgöra vilka dagar som är över de 90e percentilen.
#Detta görs med ett centrerat glidande medelvärdet för volatilitet:

FONSTER = 22        # dagar i det glidande medelvärdet
PERCENTIL = 0.90   # gräns för orolig
MIN_LANGD = 22   # en period måste vara minst 22 handelsdagar
MAX_AVBROTT = 22    # lugna avbrott kortare än 22 dagar fylls i

#Här skapas det glidande medelvärdet på 22 dagar
vol_20d = np.sqrt(252 * data["faktisk"].rolling(FONSTER, center=True, min_periods=15).mean())

#definerar gräns och de värden som överstiger gräns
grans = vol_20d.quantile(PERCENTIL)
hog = (vol_20d > grans).astype(int).to_numpy().copy()

#Denna funktionen gör om varje dag till perioder av antingen oroliga eller lugna dagar.
def strackor(x):
    s, start = [], 0
    for i in range(1, len(x) + 1):
        if i == len(x) or x[i] != x[start]:
            s.append((start, i - 1, x[start]))
            start = i
    return s


# Här fylls kortare lugna avbrott in som oroliga
for a, b, v in strackor(hog):          
    if v == 0 and a > 0 and b < len(hog) - 1 and (b - a + 1) < MAX_AVBROTT:
        hog[a:b + 1] = 1

# Här tas korta oroliga perioder bort
for a, b, v in strackor(hog):          
    if v == 1 and (b - a + 1) < MIN_LANGD:
        hog[a:b + 1] = 0

#Här defineras de olika kandidaterna för de oroliga perioderna
kandidater = [(data["date"][a], data["date"][b], b - a + 1) for a, b, v in strackor(hog) if v == 1]

#Här skrivs printas de ut i en tabell.
print(f"Möjliga oroliga perioder (gräns {grans:.1f} % årlig volatilitet):")
for start, slut, n in kandidater:
    print(f'    "{start.year}": ("{start.date()}", "{slut.date()}"),   # {n} handelsdagar')

##
print()
##

# Här plottas hela perioden med kmandidaterna markerade i oranget.
fig, ax = plt.subplots(figsize=(11, 4))

ax.plot(data["date"], np.sqrt(252 * data["faktisk"]), color="lightgray", lw=0.5, label="Faktisk (daglig)")
ax.plot(data["date"], vol_20d, color="black", lw=1, label=f"Glidande medel {FONSTER} dagar")

ax.axhline(grans, color="red", ls="--", lw=0.8, label=f"Gräns ({PERCENTIL:.0%}-percentil)")

for i, (start, slut, n) in enumerate(kandidater):
    ax.axvspan(start, slut, color="orange", alpha=0.3, label="Möjlig orolig period" if i == 0 else None)

ax.set_ylabel("Årlig volatilitet (%)")
ax.set_ylim(0, vol_20d.max() * 1.5)
ax.legend(loc="upper left", fontsize=18)
ax.set_xlim(pd.Timestamp("2015-01-01"), data["date"].max())
ax.set_title("Faktisk volatilitet för OMXS30 och möjliga oroliga perioder")

plt.tight_layout()
plt.show()


#Här beräknas avkastningens medelvärde, standardaviklese, min och max värde,
#skevhet och kurtoisis ut för hela perioden. Detta för att få deskriptiv statistik för OMXS30s
# dagliga avkastning i %:
r = data["avkastning"]

print("Antal dagar med fel i datan:", fel.sum())
print("Antal dagar:", len(r))
print("Medel:", round(r.mean(), 3), " Std:", round(r.std(), 3))
print("Min:", round(r.min(), 3), "(", data.loc[r.idxmin(), "date"].date(), ")", " Max:", round(r.max(), 3), "(", data.loc[r.idxmax(), "date"].date(), ")")
print(" Skevhet:", round(r.skew(), 3), " Kurtosis:", round(r.kurt() + 3, 3))

##
print()
##

#I dessa två stycken bestäms vilka perioder som är oroliga samt lugna. 
#Datans ges en ytterligare kloumn där det ingår i vilken period den tillhör.
oroliga_perioder = {
    "Covid 2020":  ("2020-02-14", "2020-06-29"),
    "2022":        ("2022-02-08", "2022-10-18"),
    "Tullar 2025": ("2025-03-24", "2025-04-29"),
}

data["period"] = "Lugn"
for namn in oroliga_perioder:
    start, slut = oroliga_perioder[namn]
    data.loc[(data["date"] >= start) & (data["date"] <= slut), "period"] = namn


#Här skapas och progontiseras modellerna volaliteten h_t för varje modell:

#Här Prognostiseras volalitet mha moving average med ett fönster på 22 dagar.
data["MA"] = (r**2).rolling(22).mean().shift(1)

# Här Progontiseras volalitet mha exponential weighted moving average 
#med ett lamda = 0.94.
data["EWMA"] = (r**2).ewm(alpha=1 - 0.94, adjust=False).mean().shift(1)

# GARCH-modellerna defineras här:
#Laggar (1,1) för samtliga modeller
specifikationer = {
    "GARCH":     dict(vol="GARCH",  p=1, o=0, q=1),
    "GJR-GARCH": dict(vol="GARCH",  p=1, o=1, q=1),
    "EGARCH":    dict(vol="EGARCH", p=1, o=1, q=1),
}

sista_skattningsdag = (data["date"] <= "2014-12-31").sum()

#Här prgontiserar alla garchmodellerna volatiltet 
# med ett rullande fönster på 1000 dagar
FONSTER_GARCH = 1000   # antal handelsdagar i det rullande skattningsfönstret
OMSKATTNING = "D"      # Omskattning varje dag

period_kol = data["date"].dt.to_period(OMSKATTNING)
perioder = period_kol[data["date"] >= "2015-01-01"].unique()

print("Skattade parametrar för de första 1000 dagarna")

for modell in specifikationer:
    am = arch_model(r, mean="Constant", dist="normal", rescale=False, **specifikationer[modell])

    # Skattade parametrar för de första 1000 dagarna 
    res = am.fit(first_obs=sista_skattningsdag - FONSTER_GARCH, last_obs=sista_skattningsdag, disp="off")
    
    print("\n" + modell)
    print(res.params.round(3).to_string())

    # Här bestätm persitens för och halveringstid 
    # baserat på den första skattningen
    p = res.params
    if modell == "EGARCH":
        persistens = p["beta[1]"]
    elif modell == "GJR-GARCH":
        persistens = p["alpha[1]"] + p["gamma[1]"] / 2 + p["beta[1]"]
    else:
        persistens = p["alpha[1]"] + p["beta[1]"]
    print("persistens:", round(persistens, 3), " halveringstid:", round(np.log(0.5) / np.log(persistens), 1), "dagar")

    # Här progonotiseras alla dagar i utvärderingsperioden
    h = pd.Series(np.nan, index=r.index)
    for per in perioder:
        sista = (data["date"] < per.start_time).sum()      
        forsta = max(0, sista - FONSTER_GARCH)
        res_rull = am.fit(first_obs=forsta, last_obs=sista, disp="off")
        varians = am.fix(res_rull.params).conditional_volatility ** 2
        idx = period_kol == per
        h[idx] = varians[idx]
    data[modell] = h

###
print()
###

#Modellerna namges och ges värden för prognoserna 
# tillsammans med de faktiska värdet av volatilitet 
modeller = ["MA", "EWMA", "GARCH", "GJR-GARCH", "EGARCH"]
prognos = data[data["date"] >= "2015-01-01"].dropna(subset=["faktisk"] + modeller)

#Grupper av dagar indelas enligt(hela,lugn,oroliga + oroliga perioder)
grupper = {
    "Hela":   prognos,
    "Lugn":   prognos[prognos["period"] == "Lugn"],
    "Orolig": prognos[prognos["period"] != "Lugn"],
}

#Lägger till oroliga perioder i grupper
for namn in oroliga_perioder:
    grupper[namn] = prognos[prognos["period"] == namn]

#skriver ut hur många dagar ingår i varje grupp
for namn in grupper:
    print("Antal dagar", namn, ":", len(grupper[namn]))

##
print()
##

#Två funktioner som räknar ut MSE och QLike

def qlike(faktisk, h):
    return np.log(h) + faktisk / h

def mse(faktisk, h):
    return (faktisk - h) ** 2

#Dessa skapar tabeller för det genomsnittliga QLIKE och MSE
# för varje modell i modeller 

for matt_namn, matt in [("QLIKE", qlike), ("MSE", mse)]:
    
    tabell = pd.DataFrame(index=modeller)

    for namn, df in grupper.items():          
        kolumn = []
        for m in modeller:                    
            forlust = matt(df["faktisk"], df[m])   
            kolumn.append(forlust.mean())          
        tabell[namn] = kolumn
    
    
    print(matt_namn, "- medelförlust (lägre = bättre)")
    print(tabell.round(3))
    ##
    print()
    ##
    print(matt_namn, "- rang (1 = bäst)")
    print(tabell.rank().astype(int))
    ##
    print()
    ##

#Här skapas figurerna som visuellt jämför faktisk volatilitet mot prognoserna

for m in modeller:
    fig, ax = plt.subplots(figsize=(11, 4))
    
    ax.plot(prognos["date"], np.sqrt(252 * prognos["faktisk"]), color="lightgray", lw=0.6, label="Faktisk")
    
    ax.plot(prognos["date"], np.sqrt(252 * prognos[m]), lw=0.9, label=m)
    
    for i, (start, slut) in enumerate(oroliga_perioder.values()):
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(slut), color="orange", alpha=0.2, label="Orolig period" if i == 0 else None)
    
    ax.set_ylabel("Årlig volatilitet (%)")
    ax.set_title(f"{m}: prognos jämfört med faktisk volatilitet")
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    plt.show()

#Här räknas MCS ut med Qlike dagliga förluster med 10% signifikant nivå
# Block size=10 och 1000 reps
print("Model Confidence Set (QLIKE, 10 % nivå)")
for namn, df in grupper.items():
    
    forluster = pd.DataFrame({m: qlike(df["faktisk"], df[m]) for m in modeller})
    
    mcs = MCS(forluster, size=0.10, reps=1000, block_size=10, seed=1)
    mcs.compute()
    print(namn, "- kvar i MCS:", list(mcs.included))
    print(mcs.pvalues.round(3).T.to_string())
    ##
    print()
    ##

#Känslighetsanalysen görs här för varje orolig period
# Vi skifter start och slutdatum för varje period +- enligt skift
#sedan kör om förlustfunktionerna för att jämför ordningen.
SKIFT = {
    "Covid 2020":  (10, 20),
    "2022":        (10, 20),
    "Tullar 2025": (5, 10),
}

# Handelsdagskalender från utvärderingsdatan
handelsdagar = pd.DatetimeIndex(sorted(prognos["date"].unique()))

def skifta(datum, k):
    i = handelsdagar.searchsorted(pd.Timestamp(datum)) + k
    i = min(max(i, 0), len(handelsdagar) - 1)
    return handelsdagar[i]

def rang_perioder(namn_lista, start_tecken, slut_tecken):
    
    orolig = pd.Series(False, index=prognos.index)
    
    for namn in namn_lista:
        start, slut = oroliga_perioder[namn]
        ks, ke = SKIFT[namn]
        s = skifta(start, start_tecken * ks)
        e = skifta(slut, slut_tecken * ke)
        if s <= e:
            orolig |= (prognos["date"] >= s) & (prognos["date"] <= e)
    
    df = prognos[orolig]
    
    if len(df) == 0:
        return pd.Series(pd.NA, index=modeller, dtype="Int64"), 0
    
    forlust = pd.Series({m: qlike(df["faktisk"], df[m]).mean() for m in modeller})
    return forlust.rank().astype("Int64"), len(df)

varianter = [
    ("Huvudanalys",     0,  0),
    ("Tidigare start", -1,  0),
    ("Senare start",   +1,  0),
    ("Tidigare slut",   0, -1),
    ("Senare slut",     0, +1),
]

# Alla oroliga perioder tillsammans, sedan varje händelse för sig
analyser = {"Alla oroliga": list(oroliga_perioder)}
for namn in oroliga_perioder:
    analyser[namn] = [namn]

print("Känslighetsanalys - QLIKE-rang (1 = bäst)")
for rubrik, namn_lista in analyser.items():
    resultat = {}
    for variant, s, e in varianter:
        rang, n = rang_perioder(namn_lista, s, e)
        resultat[f"{variant} (n={n})"] = rang
    tabell = pd.DataFrame(resultat).T
    stabil = (tabell.nunique() == 1).all()
    print(f"\n{rubrik}" + ("  -> samma rangordning i alla varianter" if stabil else "  -> rangordningen skiftar"))
    print(tabell.to_string())
print()