// The words of the chat page and its conversations. Each message: id, author ("me" for the user), time, text, then reactions and replies.
const TEXT = {
  en: {
    title: "Team chat", channels: "Channels", people: "Direct messages", reply: "Reply", more: "More", react: "React",
    replies: count => `${count} ${count === 1 ? "reply" : "replies"}`, edit: "Edit message", remove: "Delete message", keep: "Save for later",
    dropKept: "Take off saved list", kept: "Saved", edited: "(edited)", save: "Save", cancel: "Cancel", send: "Send", thread: "Thread", close: "Close",
    write: name => `Message ${name}`, answer: "Reply in this thread", also: "Also show in the channel", now: "Now",
    reactions: {thumb: "Thumbs up", heart: "Heart", smile: "Smile", star: "Star", check: "Check mark"},
  },
  zh: {
    title: "团队聊天", channels: "频道", people: "私信", reply: "回复", more: "更多", react: "表情",
    replies: count => `${count} 条回复`, edit: "编辑消息", remove: "删除消息", keep: "收藏",
    dropKept: "取消收藏", kept: "已收藏", edited: "（已编辑）", save: "保存", cancel: "取消", send: "发送", thread: "消息回复", close: "关闭",
    write: name => `发消息到 ${name}`, answer: "回复这条消息", also: "同时显示在频道里", now: "刚刚",
    reactions: {thumb: "赞", heart: "爱心", smile: "微笑", star: "星星", check: "完成"},
  },
}[LANG];

const CONVERSATIONS = {
  en: {
    channels: {
      general: [
        ["kitchen", "Omar Haddad", "8:31 AM", "Morning all. The kitchen on our floor is open again."],
        ["coffee", "Elena Ruiz", "8:34 AM", "Finally, real coffee!", {smile: ["Tom Becker"]}],
        ["plants", "Priya Nair", "8:40 AM", "The new plants for the window side have arrived. Please give them some water on Mondays.", {heart: ["Elena Ruiz"]}],
        ["big_plant", "Omar Haddad", "8:42 AM", "The big plant next to the printer is my favorite."],
        ["charger", "Tom Becker", "8:55 AM", "Does anyone have a spare phone charger?"],
        ["drawer", "Mia Torres", "8:57 AM", "Top drawer of my desk, help yourself."],
        ["printer", "Priya Nair", "9:05 AM", "The printer on the second floor is working again."],
        ["visitors", "Marcus Bell", "9:12 AM", "We have visitors at eleven. Please keep the big room free."],
        ["lights", "Nora Quinn", "9:20 AM", "Who switched off the lights in the hall? Thank you!"],
        ["me_lights", "me", "9:21 AM", "That was me. They were on all night."],
        ["cake", "Elena Ruiz", "9:34 AM", "There is cake in the kitchen. Be quick."],
        ["cake_gone", "Tom Becker", "9:51 AM", "Too late, it is gone."],
        ["window", "Omar Haddad", "10:02 AM", "Please close the windows before you leave tonight, there may be rain."],
      ],
      launch: [
        ["welcome", "Mia Torres", "Mon 9:02 AM", "Welcome to the launch channel. All plans and dates go here."],
        ["slides", "me", "Mon 9:15 AM", "Please upload your slides by Tuesday at noon."],
        ["slides_done", "Omar Haddad", "Mon 9:40 AM", "Mine are in the shared folder.", {thumb: ["me"]}],
        ["demo", "me", "Mon 10:05 AM", "The demo is on Tuesday at 2 PM in Room B."],
        ["projector", "Elena Ruiz", "Mon 10:11 AM", "Do we need to bring a projector?"],
        ["projector_yes", "Omar Haddad", "Mon 10:14 AM", "No, Room B has one."],
        ["press", "Sam Okafor", "Mon 4:30 PM", "The press text is nearly ready. I will share it tomorrow."],
      ],
      design: [
        ["icons", "Elena Ruiz", "Mon 2:10 PM", "The new icons are in the library now."],
        ["icons_ok", "Alexa Moreau", "Mon 2:25 PM", "They look great next to the new buttons."],
      ],
      weekend: [
        ["hike", "Tom Becker", "Mon 5:45 PM", "Anyone up for a hike on Sunday?"],
      ],
    },
    people: {
      "Alex Morgan": [["morgan_1", "Alex Morgan", "Mon 11:20 AM", "Thanks for the customer list!"]],
      "Alex Moreno": [["moreno_1", "Alex Moreno", "Mon 3:12 PM", "Is the plan for this week still the same?"], ["moreno_2", "me", "Mon 3:15 PM", "I think so. I will let you know if anything changes."]],
      "Alexa Moreau": [["moreau_1", "Alexa Moreau", "Mon 4:02 PM", "I have a question about the icons, but it can wait."]],
      "Mia Torres": [["torres_1", "Mia Torres", "9:36 AM", "I have mailed you my notes."]],
      "Priya Nair": [["nair_1", "Priya Nair", "9:10 AM", "Your new chair is here."]],
    },
  },
  zh: {
    channels: {
      综合: [
        ["water", "孙悦", "8:40", "提醒一下，周四上午办公楼停水，大家提前接好水。"],
        ["meeting_room", "王磊", "8:52", "大会议室今天上午有客户来访，请先用三楼的小会议室。"],
        ["fruit", "孙悦", "9:10", "今天的水果放在前台了，自己拿。"],
        ["fruit_thanks", "周明", "9:14", "谢谢，西瓜很甜。"],
        ["access_card", "赵雨", "9:31", "谁捡到一张门禁卡？我可能掉在电梯里了。"],
        ["access_card_found", "孙悦", "9:33", "在前台，过来拿吧。"],
      ],
      设计组: [
        ["icon_color", "周明", "9:02", "图标的颜色定了吗？我这边等着更新。"],
        ["icon_gray", "赵雨", "9:06", "图标还是用灰色，不改了。"],
        ["home_color", "周敏", "9:18", "首页的主色大家想用哪一个？蓝色还是绿色？", {}, [["home_any", "赵雨", "9:21", "我都可以。"]]],
        ["font", "周敏", "9:26", "正文的字号我调大了一号，大家看看合不合适。"],
        ["font_fine", "王磊", "9:40", "大一点好，手机上看得更清楚。"],
        ["banner", "周明", "9:47", "活动横幅的尺寸我改好了，放在共享文件夹里。"],
      ],
      项目进度: [
        ["progress", "赵雨", "周一 17:20", "本周的进度表已经更新，请各组核对。"],
        ["progress_ok", "周明", "周一 17:42", "技术部的部分没有问题。"],
      ],
      吃什么: [
        ["noodles", "王磊", "周一 11:40", "楼下新开了一家面馆，中午一起去？"],
      ],
    },
    people: {
      周敏: [["min_1", "周敏", "周一 16:05", "初稿发到你邮箱了。"]],
      周明: [["ming_1", "周明", "周一 15:30", "接口文档我晚点给你。"]],
      赵雨: [["yu_1", "赵雨", "周一 14:12", "合同你看完了吗？"]],
      王磊: [["lei_1", "王磊", "周一 10:48", "客户那边已经确认了时间。"]],
    },
  },
}[LANG];
