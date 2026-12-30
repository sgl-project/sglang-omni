package sglive

import (
	"regexp"
	"slices"
	"strings"
)

// classes spells out the W and S of the patterns.
var classes = strings.NewReplacer("W", `[^\p{L}\p{N}_]`, "S", `[\s\v\x{1c}-\x{1f}\x{85}\p{Z}]`)

// risky are the labels whose press asks the user first: the gateway's RISKY
// (examples/sglive/gateway/executor/actions.py). testdata/risk.json holds both to the
// same answers.
//
// Note (Jiaxin Deng): Go's \W, \b and \s know only ASCII, Python's all of
// Unicode, so W and S stand for them. Go has no lookbehind for "(?<!in)format".
var risky = regexp.MustCompile(classes.Replace(
	`(?i)send|submit|delete|remove|pay|purchase|buy|checkout|confirm order|(?:^|W)place (?:your |the )?order|uninstall` +
		`|(?:^|[^n]|(?:^|[^i])n)format|shut ?down|发送|提交|删除|支付|付款|购买|下单|转账|卸载|关机|close window|退出应用` +
		`|發送|傳送|送出|刪除|購買|下單|轉賬|轉帳|卸載|解除安裝|關機|退出應用|結束應用` +
		`|^W*(?:立即|確認)?S*(?:發S*(?:布|佈|帖|表)|張貼)S*(?:文章|評論|留言|動態)?S*(?:按鈕)?W*$` +
		`|^W*(?:the )?(?:post|publish|tweet)(?: all| now| comment| reply| changes)?(?: button)?W*$` +
		`|^W*(?:立即|确认)?S*发S*(?:布|帖|表)S*(?:文章|评论|动态)?S*(?:按钮)?W*$`))

// spaced is a label of two Chinese characters with the space that Ant Design draws between them: 支 付 for 支付 (Pay).
var spaced = regexp.MustCompile(classes.Replace(`^S*(\p{Han})S+(\p{Han})S*$`))

// editing are the whole labels in which format is an editor's word: those that FORMATS of the gateway leaves out.
var editing = regexp.MustCompile(`(?i)^(?:(?:re)?format(?:ting)?:? +(?:cells|painter|(?:plain )?text|(?:as (?:a )?)?table|selection|document` +
	`|code|paragraph|font|numbers|picture|shape|axis|json|marks|options)|(?:number|date|cell|conditional) format(?:ting)?)[ .]*$`)

// Risky reports whether a click asks the user first: by the labels of what it
// presses, or by element, what the model says that it aims at.
func Risky(labels []string, element string) bool {
	asks := func(label string) bool {
		return risky.MatchString(spaced.ReplaceAllString(label, "$1$2")) && !editing.MatchString(label)
	}
	return asks(element) || slices.ContainsFunc(labels, asks)
}
