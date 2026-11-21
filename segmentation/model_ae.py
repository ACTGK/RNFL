import torch
import torch.nn as nn


def conv_block(in_ch, out_ch, k=3, s=1, p=1, use_bn=True, act=True):
    layers = [nn.Conv2d(in_ch, out_ch, k, s, p, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    if act:
        layers.append(nn.LeakyReLU(0.1, inplace=True))
    return nn.Sequential(*layers)


class DoubleConv(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            conv_block(in_ch, out_ch),
            conv_block(out_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):


    def __init__(self, in_ch=1, base_ch=32, latent_ch=256):
        super().__init__()
        chs = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 8]

        self.stage1 = DoubleConv(in_ch, chs[0])
        self.pool1 = nn.MaxPool2d(2)

        self.stage2 = DoubleConv(chs[0], chs[1])
        self.pool2 = nn.MaxPool2d(2)

        self.stage3 = DoubleConv(chs[1], chs[2])
        self.pool3 = nn.MaxPool2d(2)

        self.stage4 = DoubleConv(chs[2], chs[3])
        self.pool4 = nn.MaxPool2d(2)

        self.stage5 = DoubleConv(chs[3], chs[4])
        self.pool5 = nn.MaxPool2d(2)


        self.bottleneck = nn.Sequential(
            conv_block(chs[4], latent_ch),
            conv_block(latent_ch, latent_ch),
        )

    def forward(self, x):
        s1 = self.stage1(x)
        x = self.pool1(s1)

        s2 = self.stage2(x)
        x = self.pool2(s2)

        s3 = self.stage3(x)
        x = self.pool3(s3)

        s4 = self.stage4(x)
        x = self.pool4(s4)

        s5 = self.stage5(x)
        x = self.pool5(s5)

        latent = self.bottleneck(x)

        skips = [s1, s2, s3, s4, s5]
        return latent, skips


class UpBlock(nn.Module):

    def __init__(self, in_ch, skip_ch, out_ch, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        conv_in = out_ch + skip_ch if use_skip else out_ch
        self.conv = DoubleConv(conv_in, out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if self.use_skip and skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ReconDecoder(nn.Module):


    def __init__(self, latent_ch=256, base_ch=32, out_ch=1):
        super().__init__()
        chs = [base_ch * 8, base_ch * 8, base_ch * 4, base_ch * 2, base_ch]

        self.up1 = UpBlock(latent_ch, 0, chs[0], use_skip=False)
        self.up2 = UpBlock(chs[0], 0, chs[1], use_skip=False)
        self.up3 = UpBlock(chs[1], 0, chs[2], use_skip=False)
        self.up4 = UpBlock(chs[2], 0, chs[3], use_skip=False)
        self.up5 = UpBlock(chs[3], 0, chs[4], use_skip=False)

        self.out_conv = nn.Conv2d(chs[4], out_ch, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, latent):
        x = self.up1(latent)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.up5(x)
        return self.out_act(self.out_conv(x))


class MaskDecoder(nn.Module):


    def __init__(self, latent_ch=256, base_ch=32, out_ch=1):
        super().__init__()


        skip_chs = [base_ch * 8, base_ch * 8, base_ch * 4, base_ch * 2, base_ch]
        out_chs = [base_ch * 8, base_ch * 8, base_ch * 4, base_ch * 2, base_ch]

        self.up1 = UpBlock(latent_ch, skip_chs[0], out_chs[0])
        self.up2 = UpBlock(out_chs[0], skip_chs[1], out_chs[1])
        self.up3 = UpBlock(out_chs[1], skip_chs[2], out_chs[2])
        self.up4 = UpBlock(out_chs[2], skip_chs[3], out_chs[3])
        self.up5 = UpBlock(out_chs[3], skip_chs[4], out_chs[4])

        self.out_conv = nn.Conv2d(out_chs[4], out_ch, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, latent, skips):
        s1, s2, s3, s4, s5 = skips
        x = self.up1(latent, s5)
        x = self.up2(x, s4)
        x = self.up3(x, s3)
        x = self.up4(x, s2)
        x = self.up5(x, s1)
        return self.out_act(self.out_conv(x))


class DualDecoderAutoencoder(nn.Module):


    def __init__(self, in_ch=1, base_ch=32, latent_ch=256, mask_use_skips=True):
        super().__init__()
        self.encoder = Encoder(in_ch=in_ch, base_ch=base_ch, latent_ch=latent_ch)
        self.recon_decoder = ReconDecoder(latent_ch=latent_ch, base_ch=base_ch, out_ch=in_ch)
        self.mask_use_skips = mask_use_skips
        self.mask_decoder = MaskDecoder(latent_ch=latent_ch, base_ch=base_ch, out_ch=1)

    def forward(self, x):
        latent, skips = self.encoder(x)
        recon = self.recon_decoder(latent)
        mask = self.mask_decoder(latent, skips if self.mask_use_skips else [None] * 5)
        return recon, mask, latent


    @torch.no_grad()
    def predict_mask(self, x):
        self.eval()
        latent, skips = self.encoder(x)
        mask = self.mask_decoder(latent, skips if self.mask_use_skips else [None] * 5)
        return mask


    @torch.no_grad()
    def predict_recon(self, x):


        self.eval()
        latent, _ = self.encoder(x)
        return self.recon_decoder(latent)

    @torch.no_grad()
    def predict_all(self, x):


        self.eval()
        latent, skips = self.encoder(x)
        recon = self.recon_decoder(latent)
        mask = self.mask_decoder(latent, skips if self.mask_use_skips else [None] * 5)
        return recon, mask

    def freeze_recon_branch(self):

        for p in self.recon_decoder.parameters():
            p.requires_grad_(False)
        self.recon_decoder.eval()

    def export_mask_only(self):


        return MaskOnlyModel(self.encoder, self.mask_decoder, self.mask_use_skips)


class MaskOnlyModel(nn.Module):

    def __init__(self, encoder, mask_decoder, use_skips=True):
        super().__init__()
        self.encoder = encoder
        self.mask_decoder = mask_decoder
        self.use_skips = use_skips

    def forward(self, x):
        latent, skips = self.encoder(x)
        return self.mask_decoder(latent, skips if self.use_skips else [None] * 5)


if __name__ == "__main__":
    model = DualDecoderAutoencoder(in_ch=1, base_ch=32, latent_ch=256, mask_use_skips=True)
    x = torch.randn(2, 1, 512, 512)
    recon, mask, latent = model(x)
    print("recon:", recon.shape)
    print("mask :", mask.shape)
    print("latent:", latent.shape)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_params/1e6:.2f}M")


    mask_only = model.predict_mask(x)
    print("inference mask:", mask_only.shape)
