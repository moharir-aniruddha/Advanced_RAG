"""The Dockerfile downloads the models by name while the image is built. If a model name in the code
changes and the Dockerfile does not, the server would download the new model at the first question
(or fail, because downloads are switched off at run time). These tests keep the two in step."""
import re

from app import config

DOCKERFILE = (config.PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")


def arg_default(name):
    match = re.search(rf"^ARG {name}=(\S+)", DOCKERFILE, re.MULTILINE)
    assert match, f"The Dockerfile has no 'ARG {name}=...' line."
    return match.group(1)


def test_dockerfile_downloads_the_models_the_code_uses():
    from app.vectordb.vector_store import SPARSE_MODEL_NAME

    assert arg_default("EMBEDDING_MODEL") == config.EMBEDDING_MODEL
    assert arg_default("SPARSE_MODEL") == SPARSE_MODEL_NAME
    assert arg_default("RERANKER_ONNX_MODEL") == config.RERANKER_ONNX_MODEL


def package_names(filename):
    lines = (config.PROJECT_ROOT / filename).read_text(encoding="utf-8").splitlines()
    return {re.split(r"[=<>\[ ]", line.strip(), maxsplit=1)[0].lower()
            for line in lines if line.strip() and not line.startswith(("#", "-r"))}


def test_the_server_requirements_do_not_pull_in_torch():
    # langchain_text_splitters imports sentence_transformers (and so torch) whenever it is installed,
    # so the only way to keep torch out of the server's memory is not to install it.
    server = package_names("requirements.txt")
    assert not server & {"sentence-transformers", "langchain-huggingface", "torch", "transformers"}
    assert {"sentence-transformers", "langchain-huggingface"} <= package_names("requirements-torch.txt")


def test_the_image_installs_only_requirements_txt():
    installs = re.findall(r"^RUN pip install (.+)$", DOCKERFILE, re.MULTILINE)
    assert installs == ["-r requirements.txt"]


def test_the_app_does_not_run_as_root_in_the_image():
    user_lines = re.findall(r"^USER (\S+)", DOCKERFILE, re.MULTILINE)
    assert user_lines and user_lines[-1] != "root"


def test_only_the_backend_code_is_copied_into_the_image():
    copies = re.findall(r"^COPY (?:--\S+ )*(\S+) ", DOCKERFILE, re.MULTILINE)
    assert set(copies) == {"requirements.txt", "app", "api"}
