import torch
import torch.nn.functional as F


def evidence_to_dirichlet(raw):
    evidence = F.softplus(raw)
    alpha = evidence + 1.0
    strength = alpha.sum(dim=-1, keepdim=True)
    prob = alpha / strength
    uncertainty = 2.0 / strength.squeeze(-1)
    return evidence, alpha, prob, uncertainty


def dirichlet_stats_from_evidence(evidence):
    alpha = evidence + 1.0
    strength = alpha.sum(dim=-1, keepdim=True)
    prob = alpha / strength
    belief = evidence / strength
    uncertainty = 2.0 / strength.squeeze(-1)
    return alpha, prob, belief, uncertainty


def edl_digamma_loss(alpha, labels, num_classes=2):
    labels_onehot = F.one_hot(labels, num_classes=num_classes).float()
    strength = alpha.sum(dim=-1, keepdim=True)
    loss = labels_onehot * (torch.digamma(strength) - torch.digamma(alpha))
    return loss.sum(dim=-1).mean()
