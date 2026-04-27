import pandas as pd
MODE = "NOISY"

df1 = pd.read_csv(f"./results/{MODE}/predictions_{MODE}.csv")
df2 = pd.read_csv(f"./cnn_gru/results/{MODE}/predictions_{MODE}.csv")

df = pd.concat([df1.reset_index(drop=True), df2["CNN_GRU"]], axis=1)
df = df[["Current","True_SOC","Pure_GRU","Pure_LSTM","CNN_GRU","SARFG_CNN_GRU", "SARFG_CNN_LSTM"]]
df.to_csv(f"./results/{MODE}/merged_{MODE}.csv", index=False)