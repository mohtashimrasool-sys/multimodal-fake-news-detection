import sys
sys.path[:0]=['backend','training/data/browser_tools']
from pathlib import Path
s=Path('backend/smoke_test.py').read_text()
exec(s[:s.index('def check():')])
def check():
    from playwright.sync_api import sync_playwright
    token=request('/signup',201,body=dict(name='QA',email='qa@example.org',password='test1234'))['token']
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page()
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.add_init_script("localStorage.setItem('fnd_session',"+json.dumps(json.dumps(dict(name='QA',token=token,email='qa@example.org')))+")")
        page.goto(f'http://127.0.0.1:{port}/app/')
        page.fill('#newsText','Assam government land')
        image=io.BytesIO()
        Image.new('RGB',(320,320),'gray').save(image,format='PNG')
        page.set_input_files('#imageInput',dict(name='sample.png',mimeType='image/png',buffer=image.getvalue()))
        page.click('#analyzeBtn')
        page.wait_for_selector('#reviewButton',timeout=60000)
        before=page.inner_text('#confidenceValue')
        page.click('#reviewButton')
        page.wait_for_function('!document.getElementById("reviewButton").disabled')
        print(page.inner_text('#reviewStatus'),flush=True)
        assert page.locator('#reviewList a').count()>0
        page.fill('#sourceLink','https://example.org/other')
        assert 'No exact match' in page.locator('.source-status').first.inner_text()
        with patch('factcheck.download',return_value=[dict(link='https://factly.in/example/',date='2026-02-02',title={'rendered':'Assam government land'},content={'rendered':'Claim: Assam government land policy. Fact: The evidence shows this claim is FALSE. <a href="https://example.org/a">link</a>'})]):
            page.click('#reviewButton')
            page.wait_for_selector('a[href="https://factly.in/example/"]')
            page.fill('#sourceLink','https://example.org/a#fragment')
            assert 'links to' in page.inner_text('.source-status')
        page.set_viewport_size({'width':375,'height':800})
        assert page.evaluate("document.querySelector('.review-panel').scrollWidth <= document.querySelector('.review-panel').clientWidth")
        page.select_option('#reviewSource','factly')
        # Simulate a complete outage without a matching local index entry.
        with patch('factcheck.download',side_effect=TimeoutError), patch('factcheck.index.lookup',return_value=[]):
            page.click('#reviewButton')
            page.get_by_text('Online search unavailable',exact=False).wait_for()
        assert before==page.inner_text('#confidenceValue')
        page.evaluate("renderResult({confidence:0.42, predicted_class:0,low_confidence:true,warning_threshold:0.65,class_probabilities:{}},'sample')")
        assert 'Low confidence' in page.inner_text('#resultNotice')
        assert not errors,errors
        browser.close()
exec(s[s.index('if __name__'):])
