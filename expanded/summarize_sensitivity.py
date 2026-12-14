from pathlib import Path
import pandas as pd
P=Path(__file__).parent
def read_all(stem):
    t=pd.concat([pd.read_csv(P/f'{stem}_expanded_{s}.csv').query('batch<8') for s in range(5)],ignore_index=True)
    assert t.groupby('split').batch.nunique().eq(8).all()
    return t
df=read_all('shot_sensitivity')
coef=read_all('shot_coefficients')
assert len(df)==320 and len(coef)==1600
df.to_csv(P/'shot_sensitivity_replicates.csv',index=False)
coef.to_csv(P/'shot_sensitivity_coefficients.csv',index=False)
df.groupby(['shots','method']).mean(numeric_only=True).to_csv(P/'shot_sensitivity_summary.csv')
