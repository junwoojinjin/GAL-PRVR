from Losses.loss import GMM2Loss

def get_losses(cfg):
    return GMM2Loss(cfg)