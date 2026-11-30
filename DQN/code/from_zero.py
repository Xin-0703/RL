"""从零：一批已收集经验的 DQN 优化核心；完整在线采样见 train.py。"""
import torch
from torch import nn


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    # 一行一个状态；独热线性网络使结果可直接与 Q 表核对。
    online = nn.Linear(2, 2, bias=False)
    target = nn.Linear(2, 2, bias=False)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.SGD(online.parameters(), lr=0.2)
    states = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    actions = torch.tensor([0, 1, 0, 1])
    rewards = torch.tensor([3., -1., 8., -4.])
    next_states = torch.tensor([[0., 0.], [0., 1.], [0., 0.], [0., 0.]])
    terminated = torch.tensor([1., 0., 1., 1.])
    for step in range(600):
        with torch.no_grad():
            y = rewards + 0.9 * (1 - terminated) * target(next_states).max(dim=1).values
        prediction = online(states).gather(1, actions[:, None]).squeeze(1)
        loss = 0.5 * ((prediction - y)**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0:
            target.load_state_dict(online.state_dict())
    with torch.no_grad():
        q = online(torch.eye(2))
    print(q)
    assert torch.allclose(q, torch.tensor([[3., 6.2], [8., -4.]]), atol=1e-4)
    assert all(p.grad is None for p in target.parameters())


if __name__ == "__main__":
    main()
