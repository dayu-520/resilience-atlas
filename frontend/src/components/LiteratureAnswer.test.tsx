import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it } from 'vitest'
import { LiteratureAnswer } from './LiteratureAnswer'

function answer(content: string, live = false) {
  const citations = ['a', 'b', 'c'].map(chunk_id => ({
    chunk_id, document_id: 'doc', document_title: '城市规划', score: 1.8, snippet: '摘要',
  }))
  return renderToStaticMarkup(<LiteratureAnswer
    message={{ id: 'm', session_id: 's', role: 'assistant', content, citations, created_at: '' }}
    copied={false} live={live} onOpen={() => {}} onCopy={() => {}} onDownload={() => {}} />)
}

it('合并同篇文献并区分命中与实际引用', () => {
  const html = answer('**结论 [1，2]**，补充 [1]。')
  expect(html).toContain('引用 1 篇 · 2 个片段')
  expect(html).toContain('全部检索片段（3）')
  expect(html.match(/class="inline-cite"/g)).toHaveLength(3)
  expect(html).not.toContain('无对应原文')
})

it('无效编号不可点击，生成中暂不判定缺少引用', () => {
  expect(answer('结论 [99]')).toContain('部分引用编号无对应原文')
  expect(answer('结论 [99]')).not.toContain('class="inline-cite"')
  expect(answer('结论')).toContain('回答没有标注出处')
  expect(answer('结论', true)).not.toContain('回答没有标注出处')
  expect(answer('结论', true)).toContain('草稿')
})

it('展示核验状态徽章、缺失依据与核验反馈入口', () => {
  const html = renderToStaticMarkup(
    <LiteratureAnswer
      message={{
        id: 'm2',
        session_id: 's',
        role: 'assistant',
        content: '南区覆盖率为 81% [1]，周末数据缺失。',
        citations: [{ chunk_id: 'c1', document_id: 'd1', document_title: '模拟乙', score: 1.0, snippet: '南区 81%' }],
        answer_status: 'partial',
        missing_slots: ['周末覆盖率数据缺失'],
        created_at: '',
      }}
      copied={false}
      onOpen={() => {}}
      onCopy={() => {}}
      onDownload={() => {}}
    />,
  )
  expect(html).toContain('部分证据')
  expect(html).toContain('缺失依据：周末覆盖率数据缺失')
  expect(html).toContain('来源不支持')
  expect(html).toContain('数值有误')
  expect(html).toContain('漏文献')
})

it('带空行的 Markdown 有序列表合并为单个连续 ol，不会全部重置为 1.', () => {
  const html = answer('改造要点如下：\n\n1. 结构安全评估 [1]\n\n2. 荷载设计 [2]\n\n3. 障碍物限制 [3]')
  expect(html.match(/<ol\b/g)).toHaveLength(1)
  expect(html.match(/<li>/g)).toHaveLength(3)
})

it('生成结果不冒充人工核验，历史告警优先显示', () => {
  const render = (citation_issues: string[]) => renderToStaticMarkup(
    <LiteratureAnswer
      message={{
        id: 'turn', session_id: 's', role: 'assistant', content: '距离为500千米[1]。',
        citations: [{ chunk_id: 'chunk', document_id: 'doc', document_title: '调查', score: 1, snippet: '500米' }],
        answer_status: 'answer', citation_issues, created_at: '',
      }}
      copied={false} onOpen={() => {}} onCopy={() => {}} onDownload={() => {}}
    />,
  )
  expect(render([])).toContain('已生成')
  expect(render([])).not.toContain('已核验')
  expect(render(['unsupported_number:500千米'])).toContain('需复核')
  expect(render(['unsupported_number:500千米'])).toContain('role="alert"')
})

it('问答表格保留结构、原单元格和可点击引用', () => {
  const html = answer('规定如下 [1]。\n\n| 对象 | 最小距离 |\n| :--- | ---: |\n| **南区** | 50 米 [2] |\n| 北区 | 500 米 [3] |\n\n以上为设计值。')
  expect(html).toContain('role="region" aria-label="表格，可横向滚动" tabindex="0"')
  expect(html).toContain('<table class="markdown-table">')
  expect(html).toContain('<th scope="col" data-align="right">最小距离</th>')
  expect(html).toContain('<td data-align="left"><strong>南区</strong></td>')
  expect(html).toMatch(/<td data-align="right">50 米 <button[^>]*class="inline-cite"[^>]*>\[2\]<\/button><\/td>/)
  expect(html).toContain('<p>以上为设计值。</p>')
})

it('正确渲染行内与独立块级 LaTeX 数学公式并兼容带空格写法，不误伤货币金额', () => {
  const html = answer(
    '紧凑度按公式 $ \\frac{4\\pi A}{L^2} $ 计算，其中 $ A $ 为面积，$ L $ 为周长 [1]，单次成本约 $100 至 $200。\n\n$$\n\\max Z = \\sum_{i \\in I} \\omega_i u_i \\tag{3}\n$$',
  )
  expect(html).toContain('class="math-inline"')
  expect(html).toContain('class="katex"')
  expect(html).toContain('class="math-display-block"')
  expect(html).not.toContain('$ \\frac{4\\pi A}{L^2} $')
  expect(html).toContain('$100 至 $200')
})

it('遇到未闭合或粘连的 $$ 及异常 LaTeX 时安全降级，绝不吞并正文或渲染红色 KaTeX 报错', () => {
  const html = answer(
    '推导如下 [1]：\n\n$$\n\\eta_k = 0.70 D_k \\tag{8}\n$$η 为一级枢纽候选位置的排序得分。\n\n$$\n\\invalidcommand{oops\n\n### 下一节标题\n\n正文段落绝不能被公式吞并或变红 [2]。',
  )
  expect(html).toContain('class="math-display-block"')
  expect(html).toContain('η 为一级枢纽候选位置的排序得分。')
  expect(html).toContain('正文段落绝不能被公式吞并或变红')
  expect(html).not.toContain('#cc0000')
  expect(html).not.toContain('katex-error')
})
