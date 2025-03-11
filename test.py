# you must import torch first. 
import torch
import myadd

# テスト用のtensorを作成
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

# myadd_cppを使用して足し算を実行
result = myadd.myadd(x, y)

print("x:", x)
print("y:", y)
print("result:", result)
