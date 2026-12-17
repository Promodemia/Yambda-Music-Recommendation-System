import hashlib
import os
import sys
import urllib.request

from pyspark.sql import SparkSession

from src.config import WORK


def create(*, driver_memory="12g"):
    for folder in ("scratch", "spark-events"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    builder = SparkSession.builder
    if os.name == "nt":
        import jdk4py
        import pyspark

        os.environ["JAVA_HOME"] = os.path.relpath(jdk4py.JAVA_HOME)
        import ctypes

        short = ctypes.create_unicode_buffer(32768)
        if not ctypes.windll.kernel32.GetShortPathNameW(
            os.path.dirname(pyspark.__file__), short, len(short)
        ):
            raise ctypes.WinError()
        os.environ["SPARK_HOME"] = short.value
        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
        jar = WORK / "local-fs.jar"
        if not jar.exists():
            urllib.request.urlretrieve(
                "https://repo.maven.apache.org/maven2/com/globalmentor/hadoop-bare-naked-local-fs/0.1.0/hadoop-bare-naked-local-fs-0.1.0.jar",
                jar,
            )
        if (
            hashlib.sha256(jar.read_bytes()).hexdigest()
            != "e0cc30fb0531eb0b59468dc0abf5b257533d2365b5e9f45e795edd707aa78c62"
        ):
            raise ValueError("Invalid Hadoop adapter")
        if not ctypes.windll.kernel32.GetShortPathNameW(str(jar), short, len(short)):
            raise ctypes.WinError()
        builder.config("spark.driver.extraClassPath", short.value.replace("\\", "/"))
        builder.config(
            "spark.hadoop.fs.file.impl",
            "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem",
        )
    return (
        builder.master("local[6]")
        .appName("Yambda50M")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", "96")
        .config("spark.local.dir", os.path.relpath(WORK / "scratch"))
        .config("spark.ui.enabled", "true")
        .config("spark.eventLog.enabled", "true")
        .config("spark.eventLog.dir", (WORK / "spark-events").as_uri())
        .getOrCreate()
    )
