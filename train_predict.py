from pathlib import Path
import numpy as np, pandas as pd
from catboost import CatBoostRegressor
DATA=Path("data")
def feat(frame):
    x=frame.drop(columns=["load_id","posted_rate","predicted_rate"],errors="ignore").copy()
    dt=pd.to_datetime(x.pop("date"),errors="coerce")
    x["month"]=dt.dt.month; x["day"]=dt.dt.day; x["dayofweek"]=dt.dt.dayofweek
    x["dayofyear"]=dt.dt.dayofyear; x["is_weekend"]=(dt.dt.dayofweek>=5).astype(int)
    x["route"]=x["pickup"].fillna("Unknown").astype(str)+"__"+x["delivery"].fillna("Unknown").astype(str)
    for c in ["pickup_lat","pickup_lon","delivery_lat","delivery_lon"]:
        if c not in x: x[c]=np.nan
    x["lat_diff"]=x.delivery_lat-x.pickup_lat; x["lon_diff"]=x.delivery_lon-x.pickup_lon
    x["abs_lat_diff"]=x.lat_diff.abs(); x["abs_lon_diff"]=x.lon_diff.abs()
    for c in ["distance","weight"]:
        if c not in x: x[c]=np.nan
        x[c]=pd.to_numeric(x[c],errors="coerce")
    x["weight_per_mile"]=x.weight/x.distance.replace(0,np.nan)
    x["distance_log"]=np.log1p(x.distance.clip(lower=0))
    cats=[c for c in ["pickup","delivery","equipment","route"] if c in x]
    for c in cats: x[c]=x[c].fillna("Unknown").astype(str)
    for c in x.columns:
        if c not in cats: x[c]=pd.to_numeric(x[c],errors="coerce")
    return x,cats
def main():
    tr=pd.read_csv(DATA/"train_test.csv"); va=pd.read_csv(DATA/"validation.csv")
    tm=pd.read_csv(DATA/"validation_predictions_template.csv"); de=pd.read_csv(DATA/"december_chart_inputs.csv")
    X,cat=feat(tr); V,_=feat(va); D,_=feat(de)
    V=V.reindex(columns=X.columns); D=D.reindex(columns=X.columns)
    m=CatBoostRegressor(iterations=180,depth=6,learning_rate=.06,loss_function="MAE",
        l2_leaf_reg=8,random_seed=42,verbose=100)
    m.fit(X,tr.posted_rate.astype(float),cat_features=cat)
    pred=np.maximum(m.predict(V),.01); mp=pd.Series(pred,index=va.load_id).to_dict()
    result=tm[["load_id"]].copy(); result["predicted_rate"]=result.load_id.map(mp)
    if result.predicted_rate.isna().any(): raise ValueError("Unmatched validation IDs")
    result.to_csv("validation_predictions.csv",index=False)
    de["predicted_rate"]=np.maximum(m.predict(D),.01)
    de.to_csv(DATA/"december_chart_inputs.csv",index=False)
if __name__=="__main__": main()
