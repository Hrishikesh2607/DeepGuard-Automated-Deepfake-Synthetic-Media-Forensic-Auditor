from src.ui.timeline_component import timeline_html

def test_timeline_embeds_data_and_escapes_script_tags():
    html = timeline_html([{"timestamp_s": 1.0, "cnn_prob": 0.9, "smoothed_prob": 0.8}],
                         [{"start_s": 1.0, "end_s": 1.0, "peak_prob": 0.9}], 1.0, "http://x/v</script>")
    assert '"t": 1.0' in html
    assert "v<\\/script>" in html