import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb

BASE_DIR = Path(r"C:\Data_internal_external\AndhraPradesh_chilling_centre_data")
sys.path.append(str(BASE_DIR))

from compare_models_ap import load_data, TEST_ORIGINS, COW_HORIZON_FEATS, BUF_HORIZON_FEATS

cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_data()

def test_blend(mt, w_lgb, w_ridge):
    feats_map = COW_HORIZON_FEATS if mt == 'COW' else BUF_HORIZON_FEATS
    piv_r = piv_rate_cow if mt == 'COW' else piv_rate_buf
    piv_v = piv_vol_cow if mt == 'COW' else piv_vol_buf
    mt_tdf = tdf[tdf['milk_type'] == mt].copy()
    rec_wt = 24.0 if mt == 'COW' else 12.0
    
    batch_q1, batch_q2, batch_n1 = [], [], []
    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf['origin'] == o]['plant'].unique()
        active = [p for p in piv_r.columns if p in plants_in_origin and piv_r.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_v.loc[o, active].fillna(1.0).to_dict()
        preds_by_h = {}
        for h in range(1, 7):
            h_feats = [f for f in feats_map[h] if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf['horizon'] == h) & (mt_tdf['target_month'] <= o) & mt_tdf['target'].notna()].copy()
            test = mt_tdf[(mt_tdf['horizon'] == h) & (mt_tdf['origin'] == o) & mt_tdf['plant'].isin(active)].copy()
            if len(train) < 5 or len(test) == 0:
                continue
            
            age = (o - train['target_month']).dt.days / 30.4
            sw = np.exp(-np.log(2.0) * age / rec_wt)
            
            imp = SimpleImputer(strategy='median', keep_empty_features=True)
            X_tr_raw = imp.fit_transform(train[h_feats])
            X_te_raw = imp.transform(test[h_feats])
            
            scl = StandardScaler()
            X_tr_scl = scl.fit_transform(X_tr_raw)
            X_te_scl = scl.transform(X_te_raw)
            
            # Model 1: Ridge
            ridge = Ridge(alpha=150.0).fit(X_tr_scl, train['target'], sample_weight=sw)
            p_ridge = ridge.predict(X_te_scl)
            
            # Model 2: LightGBM
            gbm = lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=50,
                                    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                    random_state=42, verbose=-1)
            gbm.fit(X_tr_raw, train['target'], sample_weight=sw)
            p_gbm = gbm.predict(X_te_raw)
            
            pred_delta = w_lgb * p_gbm + w_ridge * p_ridge
            test['pred_rate'] = test['rate_t'] + pred_delta
            test['actual_rate'] = test['rate_t'] + test['target']
            preds_by_h[h] = test.set_index('plant')
            
            if h == 1:
                v_t = test.dropna(subset=['actual_rate', 'pred_rate'])
                if len(v_t) > 0:
                    w = [wts_dict.get(p, 1.0) for p in v_t['plant']]
                    batch_n1.append(np.average(np.abs(v_t['pred_rate'] - v_t['actual_rate']), weights=w))
                    
        for q_name, q_h, b_list in [('Q1', [1,2,3], batch_q1), ('Q2', [4,5,6], batch_q2)]:
            q_act, q_pred, q_wts = [], [], []
            for p in active:
                p_acts = [preds_by_h[h].loc[p, 'actual_rate'] for h in q_h if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, 'actual_rate'])]
                p_preds = [preds_by_h[h].loc[p, 'pred_rate'] for h in q_h if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, 'pred_rate'])]
                if len(p_acts) == len(q_h) and len(p_preds) == len(q_h):
                    q_act.append(np.mean(p_acts))
                    q_pred.append(np.mean(p_preds))
                    q_wts.append(wts_dict.get(p, 1.0))
            if len(q_act) > 0:
                b_list.append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))
    print(f"{mt} (w_lgb={w_lgb:.1f}, w_ridge={w_ridge:.1f}): N+1={np.mean(batch_n1):.2f}, Q1={np.mean(batch_q1):.2f}, Q2={np.mean(batch_q2):.2f}")

print("--- COW BLEND EXPERIMENTS ---")
for wl in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
    test_blend('COW', wl, 1.0 - wl)

print("\n--- BUFFALO BLEND EXPERIMENTS ---")
for wl in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
    test_blend('BUFFALO', wl, 1.0 - wl)
