<img width="3762" height="1672" alt="Axelerate_labs" src="https://github.com/user-attachments/assets/0ec24999-60f5-4c8b-b26f-b58ba1d03907" />

> ⚠️ **Experimental reference implementations of models.** Axelerate Labs provides model
> implementations that enable model evaluation and demonstration on Axelera hardware. It is not part of an
> Axelera product, and is not officially supported, and carries no warranty or maintenance
> guarantees. APIs, packages, and behavior may change or break without notice. Use it as a
> starting point and reference for your own model and application development.
> 
> ⚠️ These models have not yet been optimized and are not necessarily representative
> of full performance capabilities on our hardware. We will publish updates as we
> continue working on each model.

# Axelerate Labs

Axelerate Labs offers ready-to-run models and custom benchmarking pipelines for Axelera AI hardware, built on top of the Voyager SDK. Each model is self-contained with its own documentation, requirements and performance measurements. 

This repository offers models on top of what Voyager SDK offers in the Model Zoo [link](https://github.com/axelera-ai-hub/voyager-sdk/blob/latest/docs/reference/models/model-zoo.md). The models found in the Voyager Model Zoo are certified with every Voyager SDK release, are integrated in end-to-end pipelines via the Pipeline Builder and go through rigorous accuracy, performance evaluation; the models in this repo are offered primarily for evaluation and demonstration purposes.


## Models

| [![ADNet](models/adnet/metis/assets/thumbnail.gif)](models/adnet/README.md)<br>[**ADNet**](models/adnet/README.md) · **lane detection** | [![DINOv3](models/dinov3/assets/thumbnail.png)](models/dinov3/README.md)<br>[**DINOv3**](models/dinov3/README.md) · **image features** | [![MixFormerV2](models/mixformerv2/assets/thumbnail.gif)](models/mixformerv2/README.md)<br>[**MixFormerV2**](models/mixformerv2/README.md) · **single-object tracking** |
|:---:|:---:|:---:|
| [![OSTrack](models/ostrack/assets/thumbnail.gif)](models/ostrack/README.md)<br>[**OSTrack**](models/ostrack/README.md) · **single-object tracking** | [![SiamRPN++](models/siamrpn_pp/assets/thumbnail.gif)](models/siamrpn_pp/README.md)<br>[**SiamRPN++**](models/siamrpn_pp/README.md) · **single-object tracking** | [![SuperPoint](models/superpoint/assets/thumbnail.gif)](models/superpoint/README.md)<br>[**SuperPoint**](models/superpoint/README.md) · **keypoint tracking** |
| [![ViTPose-B](models/vitpose/assets/thumbnail.gif)](models/vitpose/README.md)<br>[**ViTPose-B**](models/vitpose/README.md) · **human pose** |   |   |

All models run on Axelera hardware with the Voyager SDK. See [models/](models/README.md) for the shared layout and the benchmark setup.

## Links

- [Axelera AI](https://www.axelera.ai) — product page and company info
- [Voyager SDK](https://github.com/axelera-ai-hub/voyager-sdk) — runtime, driver, model zoo
- [Axelera Community Forum](https://community.axelera.ai) — technical support and blog posts
- [Axelera Customer Portal](https://support.axelera.ai) — firmware and technical guides

## Contributing and support

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Every commit must be signed off
under the [Developer Certificate of Origin](DCO). Support is best-effort only: see [SUPPORT.md](SUPPORT.md).

## License

Axelerate Labs is released under the [Apache License 2.0](LICENSE). The upstream models keep their own
licenses, named in each model's README.
