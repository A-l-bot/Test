# PCA 人臉與指紋門禁

門鎖整合流程在 `pca_face.py access`。它會載入現有 `model.npz` 和 HLK-ZW101 已登記的指紋模板，不會重新拍照、訓練或登記。`users.json` 只用來顯示指紋 ID 對應的人名；沒有此檔案時仍可用指紋開門。

```bash
python pca_face.py access \
  --model /path/to/model.npz \
  --serial-port /dev/ttyUSB0 \
  --users /home/group2/finger/users.json
```

預設 PIR 預熱 10 秒，連續 5 次（每次間隔 0.2 秒）偵測到人後，攝影機和指紋輪詢啟動。最後一次偵測到人後，驗證時段維持 30 秒；可用 `--pir-warmup`、`--session-seconds` 和 `--unlock-seconds` 調整。攝影機運作時會讀取光敏電阻，環境暗便亮藍燈補光（預設暗時為高電平，可用 `--dark-is-low` 反轉）。

人臉或指紋其中一項驗證成功便開門 3 秒；指紋連續錯誤 3 次會響警報。室內按鈕任何時候都可開門，並讓蜂鳴器短響一次。開門亮綠燈，關門亮紅燈；按 `q` 或 `Ctrl+C` 結束程式。

預設 BCM 腳位如下，可透過 `--pir-pin`、`--ldr-pin`、`--blue-pin`、`--relay-pin`、`--buzzer-pin`、`--green-pin`、`--red-pin` 和 `--button-pin` 調整：

| 元件 | BCM 腳位 |
| --- | ---: |
| PIR 人體感應器 | 21 |
| 光敏電阻數位輸出 | 25 |
| 藍燈 | 23 |
| 繼電器 | 26 |
| 蜂鳴器 | 17 |
| 綠燈 | 27 |
| 紅燈 | 22 |
| 室內按鈕 | 12 |

需要安裝 OpenCV、NumPy、gpiozero、pyserial 和 `adafruit-circuitpython-fingerprint`，並在 Raspberry Pi 上按實際模組調整感應器輸出電平及繼電器接線。
