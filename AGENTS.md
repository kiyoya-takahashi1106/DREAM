• 指摘事項

  1. [高] --conv_kernel_size の偶数指定で学習・評価が必ず失敗します。
     model/pretrained_model.py:45 は padding=kernel_size // 2 を使うため、偶数カーネルでは Conv1D の出力長が入力より 1
     長くなります。一方 valid_mask は元の長さのまま model/pretrained_model.py:139 に渡され、Transformer が shape
     mismatch を起こします。実際に conv_kernel_size=2 で Expected key_padded_mask.shape[1] to be 6, but got 5 を再現しま
     した。奇数値に制限するか、長さ保存を保証する実装にしてください。

    → 奇数値も許すようにして下さい。（Convの設定で、padding="same"とかにしたら出来そう、これじゃ出来なかったら他のことして下さい）s