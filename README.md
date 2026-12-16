# Speech-Intelligibility-Prediction-using-pre-trained-State-of-the-Art-Speech-Recognition

## Installation

### Needed packages

#### ffmpeg
The version needs to be compatible with other libraries, __6.1.1-3ubuntu5__ seems sufficient for this setup.
The search for compatible versions on the system seems to happen automatically and doesn't need to be applied manually.
```bash

#### pip

#### nvidia-smi
On Cerberus:
NVIDIA-SMI version  : 580.159.03
NVML version        : 580.159
DRIVER version      : 580.159.03
CUDA Version        : 13.0

On Sontra:
NVIDIA-SMI version  : 595.71.05
NVML version        : 595.71
DRIVER version      : 595.71.05
CUDA Version        : 13.2

## nvidia-smi
On Cerberus:
version 3.0.2


On Snotra:
?

sudo apt-get install ffmpeg
```
### pip and venv

Self-explanitory. Install the packages from requirement.txt. IF models are to be tuned or if a transcription experiment
is supposed to be done with the modified packages, they need to be cloned and installed via pip: 
https://github.com/DamianAtlass/sip_whisper
https://github.com/DamianAtlass/sip-nemo-speech

The packages had to be installed with the -e option for me to work together with this repository.

```bash
python3 -m venv .venv
. .venv/bin/activate 
pip install -r requirements.txt

pip install -e /path/to/sip_whipser/
pip install -e /path/to/sip-nemo-toolkit/
```
## Overview of most important files

[run_task.py](run_task.py)
- is the first file to run when an experiment is conducted 

[inference.py](inference.py)

- executes all transcription for grid_bc an the avsec, from singular transcriptions to forced alignment

[evaluate_utils.py](utils/evaluate_utils.py)

- collects the raw experiment data and transforms them into dataframes
- computes all the metrics

[MetricWrapper.py](utils/MetricWrapper.py)

- class that wrapps all metrics, from MTD to dispersion


[train_whisper](train_whisper.py)
- contains the fine-tuning script for Whisper

[train_parakeet.py](train_parakeet.py)
- contains the fine-tuning script for Parakeet


## Setup

### .env

It is required to be set up a .env file, IF experiments (trasncriptns/fine-tuning) are to be conducted.
The .env_template can be used as a template. Remember to rename the final file.

### Required data
(only needed if experiments/fine-tuning is to be conducted)
Clean grid is downloaded automatically if used (this might be currently buggy due the the resource maybe not being onlien anymore).
Data regarding the GridIntelligibilityDatabase need to be moved into /project_root/datasets like this:
Update: resource to download whisper from might be down
```bash
cd /project_root/datasets
mkdir GridIntelligibilityDatabase && cd GridIntelligibilityDatabase
cp -r /mtec/db/speech/audio/grid/extra/GridIntelligibilityDatabase/BC2007wavs .
cp -r /mtec/public/damian/listener_data .
cp -r /mtec/db/speech/audio/grid/GRID/align/word16kHz .
```

### pytest

To check the functionality, first the file __my_pytest__ needs to be made executable:
```bash
chmod +x my_pytest
```
The file exists, because pytest that run cuda won't run in a chain and will get stuck.

Run the tests with:
```bash
pytest # runs only the regular tests

bash my_pytest #runs the regular tests AND the tests for the fine-tuning, which takes a lot longer
```

## Running the evaluation scripts
Those scripts were mostly used the generate the plots but also the gather detailed 
information about the characteristics of the collected data.
For the evaluation scripts, the experiment data is needed.

The needed data includes:
- needed data included the dataframes which keep the distilled experiment data.
- stoi scores for Grid samples
- the used datasets (some of the eval scripts analyze them to some degree)

Copy the needed file into the project root dir:

```bash
# while being in the project root directory:
cp -r /mtec/public/damian/needed_files/* .
```

The *.ipynb files in the root directory of the repository should now run without error.

## Run an experiment

An experiment can now be run with:

```bash

# inference
python3 run_task.py -f inference_config_template.yaml
```

```bash

# inference
python3 run_task.py -f training_config_template.yaml
```

Please look into the config template or in the classes in [new_config_dataclass.py](utils/new_config_dataclass.py), which represents a config.