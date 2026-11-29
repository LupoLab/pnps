`Config.exact_windows` collects a scan's windowed spectra through each window's exact
hard disc, applied to the nonlinear part of every plane, in place of its rendering on the
momentum grid. With the solprop reduction (what `reduction='auto'` resolves to) solprop
does it on its backend, as apertures with the `exact` profile on the `nonlinear` field
(its SEP 53), so a GPU run keeps its speed and no field leaves the device. With
`reduction='host'` this package does it with its own masks, the reference; the memory
budget then counts the masks and the held input. A window whose disc reaches the grid's Nyquist limit on the band is refused.
