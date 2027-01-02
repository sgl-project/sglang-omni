package org.sglang.voxt

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.os.Build
import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.MoreHoriz
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.DateFormat
import java.util.Date
import java.util.Locale

// Dialogs and popup menus have their own accessibility roots.
@OptIn(ExperimentalComposeUiApi::class)
internal fun Modifier.expose_test_tags(): Modifier = semantics { testTagsAsResourceId = true }

@Composable
internal fun recording_time(created_milliseconds: Long): String {
    val locale = LocalConfiguration.current.locales[0]
    val format = remember(locale) { DateFormat.getTimeInstance(DateFormat.SHORT, locale) }
    return format.format(Date(created_milliseconds))
}

internal fun Context.copy_text(text: String) {
    getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Voxt", text))
    if (Build.VERSION.SDK_INT < 33) Toast.makeText(this, R.string.copied, Toast.LENGTH_SHORT).show()
}

internal fun Context.share_text(text: String) {
    val share = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
    startActivity(Intent.createChooser(share, getString(R.string.share)))
}

@Composable
internal fun Caption(text: String, modifier: Modifier = Modifier) {
    Text(text, modifier, color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 14.sp, lineHeight = 20.sp)
}

@Composable
internal fun Heading(title: Int, back: (() -> Unit)? = null, actions: @Composable () -> Unit = {}) {
    Row(Modifier.fillMaxWidth().heightIn(min = 64.dp), verticalAlignment = Alignment.CenterVertically) {
        if (back != null) IconButton(back, Modifier.testTag("navigation.back")) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, stringResource(R.string.back)) }
        Text(stringResource(title), fontSize = if (back == null) 29.sp else 21.sp, fontWeight = FontWeight.Bold,
            modifier = Modifier.weight(1f), lineHeight = 32.sp)
        actions()
    }
}

@Composable
internal fun Options(tag: String, choices: List<Pair<Int, String>>, select: (Int) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        IconButton({ expanded = true }, Modifier.testTag(tag).size(48.dp)) {
            Box(Modifier.background(MaterialTheme.colorScheme.surface, CircleShape).size(36.dp), contentAlignment = Alignment.Center) {
                Icon(Icons.Outlined.MoreHoriz, stringResource(R.string.more))
            }
        }
        DropdownMenu(expanded, { expanded = false }, Modifier.expose_test_tags()) {
            choices.forEach { (choice, action_tag) ->
                DropdownMenuItem(text = { Text(stringResource(choice)) }, modifier = Modifier.testTag(action_tag),
                    onClick = { expanded = false; select(choice) })
            }
        }
    }
}

@Composable
internal fun Group(title: Int? = null, content: @Composable ColumnScope.() -> Unit) {
    if (title != null) Caption(stringResource(title), Modifier.padding(start = 12.dp, top = 12.dp, bottom = 6.dp))
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).background(MaterialTheme.colorScheme.surface), content = content)
    Spacer(Modifier.size(10.dp))
}

@Composable
internal fun Line(title: String, modifier: Modifier = Modifier, value: String = "", selected: Boolean? = null, action: (() -> Unit)? = null) {
    Row(modifier.fillMaxWidth().then(if (action != null) Modifier.clickable(onClick = action) else Modifier)
        .heightIn(min = 54.dp).padding(horizontal = 16.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(title, fontSize = 16.sp, modifier = Modifier.weight(1f), lineHeight = 22.sp)
        if (value.isNotEmpty()) Text(value, color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 14.sp,
            maxLines = 2, textAlign = TextAlign.End, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
        when {
            selected == true -> Icon(Icons.Outlined.Check, stringResource(R.string.enabled), Modifier.size(20.dp))
            action != null && selected == null -> Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, Modifier.size(20.dp),
                tint = MaterialTheme.colorScheme.onSurfaceVariant)
            else -> Unit
        }
    }
}

@Composable
internal fun Divider() = HorizontalDivider(Modifier.padding(start = 16.dp), thickness = 0.5.dp)

@Composable
internal fun Toggle(tag: String, title: Int, value: Boolean, hint: Int? = null, enabled: Boolean = true, save: (Boolean) -> Unit) {
    Toggle(tag, stringResource(title), value, hint, enabled, save)
}

@Composable
internal fun Toggle(tag: String, title: String, value: Boolean, hint: Int? = null, enabled: Boolean = true, save: (Boolean) -> Unit) {
    Row(Modifier.testTag(tag).fillMaxWidth().toggleable(value, enabled, Role.Switch, save).padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Column(Modifier.weight(1f)) {
            Text(title, color = if (enabled) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant)
            if (hint != null) Caption(stringResource(hint), Modifier.padding(top = 4.dp))
        }
        Switch(value, onCheckedChange = null, enabled = enabled)
    }
}

@Composable
internal fun Confirm(message: String, accept: Int, dismiss: () -> Unit, close_on_accept: Boolean = true, on_accept: () -> Unit) {
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), text = { Text(message) },
        confirmButton = { TextButton({ if (close_on_accept) dismiss(); on_accept() }, Modifier.testTag("dialog.confirm")) { Text(stringResource(accept)) } },
        dismissButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
}

internal enum class LanguageUse(val title: Int, val tag: String) {
    TARGET(R.string.translate_to, "voice.translate.targetLanguage"), MAIN(R.string.speech_language, "language.main"), OTHER(R.string.other_languages, "language.others"),
}

@Composable
internal fun LanguagePicker(app: Voxt, settings: Preferences, use: LanguageUse = LanguageUse.TARGET, compact: Boolean = false) {
    val locale = LocalConfiguration.current.locales[0]
    var choose by remember { mutableStateOf(false) }
    val automatic = stringResource(R.string.auto_detect)
    fun display(code: String) = if (code.isBlank()) automatic else Locale.forLanguageTag(code).getDisplayName(locale)
    val selected = when (use) {
        LanguageUse.TARGET -> listOf(settings.target)
        LanguageUse.MAIN -> listOf(settings.main_language)
        LanguageUse.OTHER -> settings.other_languages
    }
    val label = selected.joinToString(", ", transform = ::display)
    if (compact) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Caption(stringResource(use.title), Modifier.weight(1f))
            TextButton({ choose = true }, Modifier.testTag(use.tag)) {
                Row(Modifier.background(MaterialTheme.colorScheme.surface, CircleShape).padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically) {
                    Text(label, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Icon(Icons.Outlined.ExpandMore, null, Modifier.size(18.dp))
                }
            }
        }
    } else Line(stringResource(use.title), value = label, modifier = Modifier.testTag(use.tag)) { choose = true }
    if (choose) AlertDialog(onDismissRequest = { choose = false }, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(use.title)) },
        text = {
            var query by remember { mutableStateOf("") }
            val options = remember(use, settings.main_language, locale) {
                val codes = when (use) {
                    LanguageUse.TARGET -> translation_languages
                    LanguageUse.MAIN -> listOf("") + spoken_languages
                    LanguageUse.OTHER -> spoken_languages - settings.main_language
                }
                codes.associateWith { code ->
                    val language = Locale.forLanguageTag(code)
                    listOf(code, display(code), language.getDisplayName(language), language.getDisplayName(Locale.ENGLISH),
                        language.getDisplayName(Locale.SIMPLIFIED_CHINESE))
                }
            }
            Column {
                Search("language.search", query, R.string.search) { query = it }
                LazyColumn(Modifier.heightIn(max = 400.dp)) {
                    items(options.filterValues { names -> names.any { it.contains(query.trim(), true) } }.keys.toList(), key = { it }) { language ->
                        val native = options.getValue(language)[2]
                        val note = when {
                            language.isEmpty() -> ""
                            native != display(language) -> native
                            else -> ""
                        }
                        Line(display(language), value = note, selected = language in selected,
                            modifier = Modifier.testTag("language.${use.name.lowercase()}.${language.ifBlank { "auto" }}")) {
                            val updated = when (use) {
                                LanguageUse.TARGET -> settings.copy(target = language)
                                LanguageUse.MAIN -> settings.copy(main_language = language, other_languages = settings.other_languages - language)
                                LanguageUse.OTHER -> settings.copy(other_languages = if (language in selected) selected - language else selected + language)
                            }
                            app.save(updated)
                            if (use != LanguageUse.OTHER) choose = false
                        }
                    }
                }
            }
        }, confirmButton = { TextButton({ choose = false }, Modifier.testTag(if (use == LanguageUse.OTHER) "dialog.close" else "dialog.cancel")) {
            Text(stringResource(if (use == LanguageUse.OTHER) R.string.done else R.string.cancel))
        } })
}
