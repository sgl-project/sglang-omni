// [id, topic, title, ...paragraphs]
const ARTICLES = {
  en: [
    ["start", 0, "Create your first notebook", "Click New notebook in the left bar, give it a name and press Enter. A notebook can hold as many pages as you like.", "Pages can be dragged into another order, and a page can hold smaller pages of its own."],
    ["import", 0, "Bring in notes from another app", "Save your notes in the other app as Markdown or plain text, then choose Import in the left bar and pick the files.", "Pictures that belong to a note come along if they are in the same folder."],
    ["share", 1, "Share a notebook", "Open the notebook, click Share, and type the address of the person you want to share it with. They can read by default, and you can let them edit.", "People you share with need an account of their own. It can be a free one."],
    ["offline", 1, "Work without a connection", "Turn on Keep on this device in the notebook's settings. What you write offline is synced the next time you are connected.", "If the same page was changed in two places, you get both versions, side by side."],
    ["bin", 1, "Get a note back from the bin", "Notes you throw away stay in the bin for 30 days. Open the bin, find the note, and click Put back.", "After 30 days a note is gone for good and support cannot bring it back."],
    ["name", 2, "Change your name or email address", "Go to Settings, then Account, and click the field you want to change. A new address has to be confirmed before you can sign in with it.", "People who share a notebook with you see your new name at once."],
    ["close", 2, "Close your account", "Go to Settings, then Account, and choose Close account at the bottom of the page. You are asked for your password once more.", "Export your notebooks first. When the account is closed you are signed out on every device, and shared notebooks go to the person you shared them with first.", "Changed your mind? You are welcome to open a new account with the same address."],
    ["twostep", 2, "Sign in with two steps", "Go to Settings, then Security, and turn on Two steps. You then need a code from your phone as well as your password.", "Print the spare codes and keep them somewhere safe."],
    ["plans", 3, "What is the difference between Free and Plus?", "Free holds 500 pages and syncs two devices. Plus costs 4 dollars a month, has no limit on pages and syncs every device you own.", "You can go back to Free whenever you like. Your pages stay readable, even above the limit."],
    ["family", 3, "Foldwise for families", "One person sets up the family and invites up to five others. Everyone gets their own private notebooks and one that is shared by all.", "The family is billed monthly and can be ended at any time."],
    ["invoice", 3, "Find your invoices", "Go to Settings, then Billing. Every invoice of the last two years is listed there and can be saved as a PDF."],
  ],
  zh: [
    ["start", 0, "新建第一个笔记本", "点左栏的“新建笔记本”，起个名字，按回车就好。一个笔记本里可以放任意多页。", "页面可以拖动换顺序，一页里面还可以再放小页。"],
    ["import", 0, "从别的应用导入笔记", "先在原来的应用里把笔记存成 Markdown 或纯文本，再点左栏的“导入”，选中这些文件。", "和笔记放在同一个文件夹里的图片会一起导入。"],
    ["share", 1, "把笔记本分享给别人", "打开笔记本，点“分享”，填上对方的邮箱。对方默认只能看，你也可以允许对方编辑。", "对方需要有自己的帐号，免费的就行。"],
    ["offline", 1, "没有网络时怎么用", "在笔记本的设置里打开“保留在本机”。离线时写的内容，下次联网会自动同步。", "同一页在两个地方都改过时，两个版本会并排保留。"],
    ["bin", 1, "找回回收站里的笔记", "扔掉的笔记会在回收站里保留 30 天。打开回收站，找到那条笔记，点“放回去”。"],
    ["name", 2, "修改名字或邮箱", "进入“设置”里的“帐号”，点要改的那一栏。新邮箱要先验证，才能用来登录。"],
    ["close", 2, "注销帐号", "进入“设置”里的“帐号”，在页面最下面选“注销帐号”，再输入一次密码。", "请先导出笔记本。注销后，所有设备都会退出登录。"],
    ["twostep", 2, "打开两步登录", "进入“设置”里的“安全”，打开“两步登录”。以后登录除了密码，还需要手机上的验证码。"],
    ["plans", 3, "免费版和专业版有什么区别", "免费版最多 500 页，可以在两台设备上同步。专业版的价格是每月 18 元，页数不限，所有设备都能同步。", "随时可以换回免费版，已经写的页面都还能看。"],
    ["family", 3, "家庭版：和家人一起用", "一个人开通家庭版后，最多可以邀请五位家人。每个人都有自己的私人笔记本，另外还有一本全家共用的。", "家庭版按月计费，随时可以停用。停用后，每个人的私人笔记本都会变成免费版。", "孩子的帐号由开通的人管理，可以设置每天能用多久。"],
    ["invoice", 3, "在哪里看发票", "进入“设置”里的“帐单”，最近两年的发票都在那里，可以存成 PDF。"],
  ],
};
const WORDS = {
  en: {
    title: "Foldwise Help Centre", home: "Help Centre", contact: "Contact support", ask: "How can we help?", search: "Search",
    placeholder: "Search the help centre", topics: ["Getting started", "Notebooks and notes", "Account", "Plans and billing"],
    results: (query, count) => `${count} result${count === 1 ? "" : "s"} for “${query}”`, none: query => `Nothing found for “${query}”`,
    helpful: "Was this helpful?", yes: "Yes", no: "No", thanks: "Thanks for telling us.",
    about: "What is it about?", choose: "Choose a topic", other: "Something else", next: "Next", back: "Back",
    message: "Your message", reply: "How should we reply?", ways: ["In the app", "By email"], address: "mina@example.com",
    submit: "Send message", done: "Thanks, your message is on its way.", again: "Write another message",
  },
  zh: {
    title: "Foldwise 帮助中心", home: "帮助中心", contact: "联系客服", ask: "有什么可以帮你？", search: "搜索",
    placeholder: "搜索帮助中心", topics: ["新手入门", "笔记本和笔记", "帐号", "版本和计费"],
    results: (query, count) => `“${query}”有 ${count} 条结果`, none: query => `没有找到“${query}”`,
    helpful: "这篇有帮助吗？", yes: "有", no: "没有", thanks: "谢谢你的反馈。",
    about: "想问哪方面？", choose: "请选择", other: "其他", next: "下一步", back: "上一步",
    message: "留言", reply: "怎么回复你？", ways: ["在应用里", "用邮件"], address: "mina@example.com",
    submit: "发送留言", done: "谢谢，已经收到你的留言。", again: "再写一条",
  },
};
