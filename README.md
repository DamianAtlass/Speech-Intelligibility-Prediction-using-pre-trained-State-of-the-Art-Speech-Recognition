# Speech-Intelligibility-Prediction-using-pre-trained-State-of-the-Art-Speech-Recognition

## Installation

### Needed packages

#### ffmpeg
The version needs to be compatible with other libraries, __6.1.1-3ubuntu5__ seems sufficient for this setup. The search for compatible versions on the system seems to happen automatically and doesn't need to be applied manually.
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


On Sontra:
?

sudo apt-get install ffmpeg
```
### pip and venv

Self explanitory. Install the packages from requirement.txt. IF models are to be tuned or if a transcription
is supposed to be done with the modified packages, they need to be cloned and installed via pip: 
https://github.com/DamianAtlass/sip_whisper
https://github.com/DamianAtlass/sip-nemo-speech

The packages had to be installed with the -e option for me to work together with this repository.

```bash
python3 -m venv .venv
. .venv/bin/activate 
pip install -r requirements.txt
#optionally for editable, local package:
pip install -e /path/to/sip_whipser/
pip install -e /path/to/sip-nemo-toolkit/
```

## Setup

### .env

It is required to set up a .env file, the .env_template can be used as a template. Remember to rename the final file.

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
For the evaluation scipts, the experiment data is needed.

Copy the dataframes which keep the distilled experiment data:

```bash
# while being in the project root directors:
cp -r /mtec/public/damian/configs_and_dfs/inferences .
```