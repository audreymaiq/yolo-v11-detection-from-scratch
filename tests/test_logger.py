from yolo11.utils.logger import get_logger


def test_log_file_keeps_non_ascii_messages(tmp_path):
    log = tmp_path / "train.log"
    logger = get_logger("yolo11.test_logger", log_file=str(log))
    logger.info("AMP: chỉ hỗ trợ CUDA → disabled; class 'xe máy'")
    for h in logger.handlers:
        h.flush()
    assert "chỉ hỗ trợ CUDA → disabled; class 'xe máy'" in log.read_text(encoding="utf-8")
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)
