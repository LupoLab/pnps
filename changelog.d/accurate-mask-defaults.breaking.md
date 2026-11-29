The masks default to their accurate renderings, the ones `docs/windows.md` recommends:
input holes are the exact hard aperture (`Config.apod="area"`, `apod_param=4.0`, in
place of a supergaussian of order 16, which passed 86 % of a 1 mm hole), and collection
windows are a raised-cosine edge two momentum bins wide used as a quadrature weight
(`WindowSpec.apod="rcos"`, `weighting="quadrature"`, in place of a three-pixel tanh
amplitude filter, whose two observables described effective apertures from 0.74 to 1.12
of the nominal one). Traces computed with the defaults change. To keep the previous
rendering, set `apod="supergauss", apod_param=16.0` on `Config` and
`apod="tanh", weighting="amplitude"` on each `WindowSpec`; a Planck edge, which lies
outside the hole, now needs `weighting="amplitude"` given explicitly.
