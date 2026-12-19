# Test images and clips

Photos of ImageNet-1k classes, each released by its author under CC0 1.0 (Creative Commons Zero,
a public-domain dedication), found through [Openverse](https://openverse.org) (`license=cc0`,
`source=flickr`). Each was downscaled from its Flickr file to 512 pixels on the longer side (Pillow,
Lanczos, RGB, JPEG quality 90, metadata dropped). They are not ImageNet's images: those are pulled
at run time by the validation and never committed.

| file | class | author | source | licence | source SHA-256 |
|---|---|---|---|---|---|
| `golden_retriever.jpg` | 207 `n02099601` golden retriever | pixellaphoto | [happy-afternoon-golden-retriever-yoko](https://www.flickr.com/photos/137643065@N06/24326853815) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `4316c920a430a023` |
| `tabby_cat.jpg` | 281 `n02123045` tabby | AnnSophieQ | [Young tabby cat keeping watch](https://www.flickr.com/photos/141281588@N05/54394950545) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `8e87c6d9fdf03541` |
| `goldfish.jpg` | 1 `n01443537` goldfish | Gary Lee Todd, Ph.D. | [Kunming City Zoo Goldfish](https://www.flickr.com/photos/101561334@N08/9964726186) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `84afbf5ee7975f6e` |
| `pizza.jpg` | 963 `n07873807` pizza | Wendelin Jacober | [Pizza Time](https://www.flickr.com/photos/91619724@N04/32161856490) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `3fb94f3589a0434b` |
| `school_bus.jpg` | 779 `n04146614` school bus | Bildflut85 | [School Bus](https://www.flickr.com/photos/144218922@N07/32152937521) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `d4224ea048898ccc` |
| `banana.jpg` | 954 `n07753592` banana | Plant pests and diseases | [Banana freckle Pohnpei](https://www.flickr.com/photos/62295966@N07/5680832547) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `c9a9d1a44adeae1d` |

## Clips

A short video clip, released by its author under CC0 1.0, found on Wikimedia Commons (the file
page's licence: `{{self|cc-zero}}`, own work). It was trimmed to its first 50 frames and
downscaled with ffmpeg 8.0.1; its frames are extracted to PNG where a test needs them, never
committed.

| file | shows | author | source | licence | source SHA-256 |
|---|---|---|---|---|---|
| `calle_morelos.webm` | a walk down Calle Morelos, Mazatlán, towards a parked SUV: 50 frames, 640x360, 355/12 fps (1.69 s) | Roedor Pacheco | [Calle Morelos, Mazatlán, 22 de mayo de 2026.webm](https://commons.wikimedia.org/wiki/File:Calle_Morelos,_Mazatl%C3%A1n,_22_de_mayo_de_2026.webm) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `fe791338ba6a5aa9` |

`calle_morelos.webm`, from the source file (`fe791338ba6a5aa9…`: 1280x720 VP9, 141 frames, 4.94 s):

```sh
ffmpeg -i source.webm -map 0:v:0 -an -frames:v 50 -vf scale=640:360:flags=lanczos \
    -c:v libvpx-vp9 -crf 28 -b:v 0 -deadline good -cpu-used 1 -row-mt 1 -pix_fmt yuv420p \
    -map_metadata -1 -fflags +bitexact -flags:v +bitexact calle_morelos.webm
```
