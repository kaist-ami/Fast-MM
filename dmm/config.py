from argparse import Namespace


MODEL_CONFIGS = {
    "dmm": dict(
        architecture="vanilla", checkpoint="dmm_oh.tar", spatial_denom=2,
        res_ch_enc=32, res_ch_dec=64, res_num_dec=9, dec_conv_kernel="Vanilla",
    ),
    "fast-dmm": dict(
        architecture="fast", checkpoint="fast_dmm_ha.tar", spatial_denom=4,
        res_ch_enc=16, res_ch_dec=32, res_num_dec=36, dec_conv_kernel="5x5",
    ),
}


def model_args(model_name: str) -> Namespace:
    cfg = MODEL_CONFIGS[model_name].copy()
    cfg.update(
        res_block="Vanilla", res_ch_man=32, res_num_enc=3, res_num_sha=2,
        res_num_tex=2, res_num_man=1, enc_tex_dim=32, enc_sha_dim=32,
        enc_conv_kernel="Vanilla", dec_ch1=32, dec_ch2=32, enc_ch1=16,
        enc_ch2=16, timer=False, perceptual=False,
    )
    return Namespace(**cfg)
