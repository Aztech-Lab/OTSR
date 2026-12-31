# Citing OTSR

OTSR implements the method of

> Hao Wang, Ashish Bastola, Xin Li, Chaoyi Zhou, Xi Liu, Run Wang, Nanxiang Wang, Qian Jiang, Siyu Huang, Yalin Wang.
> **[Efficient Gaussian Image Initialization with Optimal Transport](https://arxiv.org/abs/2612.44289).**
> Accepted to [AINIME (AI for Animation)](https://mv-lab.github.io/ainime/), workshop at [WACV 2027](https://wacv.thecvf.com/Conferences/2027). arXiv:2612.44289.

```bibtex
@inproceedings{wang2027efficient,
  title         = {Efficient Gaussian Image Initialization with Optimal Transport},
  author        = {Wang, Hao and Bastola, Ashish and Li, Xin and Zhou, Chaoyi and Liu, Xi and
                   Wang, Run and Wang, Nanxiang and Jiang, Qian and Huang, Siyu and Wang, Yalin},
  booktitle     = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  month         = jan,
  year          = {2027},
  note          = {To appear},
  eprint        = {2612.44289},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.44289}
}
```

If you cite the software itself, add this repository's URL and the version tag you used. The same data is in
[CITATION.cff](CITATION.cff), which feeds GitHub's *Cite this repository* button.

## Related work

The distance-field edge pass follows

> Chris Green. *Improved alpha-tested magnification for vector textures and special effects.*
> ACM SIGGRAPH 2007 Courses.

and the Gaussian image representation builds on the line of work of GaussianImage, Image-GS and SAD (see the paper's
related-work section).
