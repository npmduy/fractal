import torch
import math
import numpy as np
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def koch_snowflake(iterations):
    angle = math.pi / 3
    rot = torch.complex(torch.tensor(math.cos(angle)), torch.tensor(math.sin(angle))).to(device)
    theta = torch.tensor([90.0, -30.0, -150.0, 90.0]) * math.pi / 180
    zs = torch.complex(torch.cos(theta), torch.sin(theta)).to(device)

    for _ in range(iterations):
        a = zs[:-1]
        b = zs[1:]
        d = (b - a) / 3
        q = torch.stack([a,
                         a + d,
                         a + d + d * rot,
                         a + 2 * d], dim=1)
        zs = torch.cat([q.reshape(-1), b[-1:]])

    return zs.cpu().numpy()


def box_count(points, box_size):
    mins = points.min(axis=0)
    idx = np.floor((points - mins) / box_size).astype(np.int64)
    occupied = np.unique(idx, axis=0)
    return len(occupied)


iterations = 6
pts = koch_snowflake(iterations)
points = np.column_stack([pts.real, pts.imag])

extent = points.max(axis=0) - points.min(axis=0)
max_box = extent.max() / 2
min_box = max_box / (3 ** iterations)

box_sizes = np.geomspace(max_box, min_box, num=20)
counts = np.array([box_count(points, s) for s in box_sizes])

log_inv_size = np.log(1 / box_sizes)
log_counts = np.log(counts)
slope, intercept = np.polyfit(log_inv_size, log_counts, 1)

theoretical_dim = math.log(4) / math.log(3)
print(f"Estimated box-counting dimension     : {slope:.4f}")
print(f"Theoretical Koch snowflake dimension : {theoretical_dim:.4f}  (log4/log3)")

plt.figure(figsize=(7, 6))
plt.plot(log_inv_size, log_counts, 'o', label='box counts')
plt.plot(log_inv_size, slope * log_inv_size + intercept, '-',
         label=f'fit: D = {slope:.4f}')
plt.xlabel('log(1 / box size)')
plt.ylabel('log(N(box size))')
plt.title('Koch snowflake: box-counting dimension')
plt.legend()
plt.tight_layout()
plt.show()
