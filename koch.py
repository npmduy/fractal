import torch
import math
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

angle = math.pi / 3
rot = torch.complex(torch.tensor(math.cos(angle)), torch.tensor(math.sin(angle))).to(device)
zs = torch.complex(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.0])).to(device)

for _ in range(6):
    a = zs[:-1]
    b = zs[1:]
    d = (b - a) / 3
    q = torch.stack([a,
                     a + d,
                     a + d + d * rot,
                     a + 2 * d], dim=1)
    zs = torch.cat([q.reshape(-1), b[-1:]])

pts = zs.cpu().numpy()
plt.figure(figsize=(16, 5))
plt.plot(pts.real, pts.imag, lw=0.7, color='black')
plt.axis('off')
plt.show()